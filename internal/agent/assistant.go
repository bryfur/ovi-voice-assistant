package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"regexp"
	"runtime/debug"
	"slices"
	"strings"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/shared"

	"github.com/bryfur/ovi-voice-assistant/internal/agent/mcp"
	"github.com/bryfur/ovi-voice-assistant/internal/config"
	"github.com/bryfur/ovi-voice-assistant/internal/ui"
)

const (
	maxTurns       = 10 // tool-calling rounds per request
	failureMessage = "Sorry, I could not process that."
)

// clockLine tells the model the time with every request, at its end: earlier
// it would keep the server from reusing what it has read before.
const clockLine = "\n[Monday, January 2, 2006, 3:04 PM]"

// LevelTrace logs every streamed model chunk; `ovi --verbose` enables it.
const LevelTrace = slog.LevelDebug - 4

var markup = strings.NewReplacer("<tool_call>", "", "</tool_call>", "", "<think>", "", "</think>", "", "**", "")

type messages = []openai.ChatCompletionMessageParamUnion

// subAgent is a nested agent the main one can call as a tool, with its own
// instructions and MCP servers.
type subAgent struct {
	Name         string       `json:"name"`
	Description  string       `json:"description"`
	Instructions string       `json:"instructions"`
	Servers      []mcp.Server `json:"mcp_servers"`

	clients []*mcp.Client
}

// Assistant answers with tools; the conversation lives in each device's Env.
type Assistant struct {
	cfg     config.LLMConfig
	client  openai.Client
	opts    []option.RequestOption // per-request extras, such as thinking off
	tools   []Tool                 // builtins and sub-agents
	clients []*mcp.Client
	subs    []*subAgent
}

// New prepares an assistant; Load reads its configuration.
func New(cfg config.LLMConfig) *Assistant { return &Assistant{cfg: cfg} }

// Load builds the API client and parses the MCP and sub-agent configs.
func (a *Assistant) Load() error {
	opts := []option.RequestOption{option.WithMaxRetries(1)}
	if a.cfg.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(a.cfg.BaseURL))
	}
	if a.cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(a.cfg.APIKey))
	}
	a.client = openai.NewClient(opts...)
	a.opts = nil
	if !a.cfg.Reasoning && a.cfg.BaseURL != "" && !strings.Contains(a.cfg.BaseURL, "api.openai.com") {
		// Local servers often ignore reasoning_effort, so also send the
		// llama.cpp / vLLM / LM Studio and ollama spellings.
		a.opts = append(a.opts,
			option.WithJSONSet("chat_template_kwargs", map[string]any{"enable_thinking": false}),
			option.WithJSONSet("think", false))
	}

	var servers []mcp.Server
	if err := parseJSON(a.cfg.MCPServers, &servers); err != nil {
		return fmt.Errorf("mcp_servers: %w", err)
	}
	a.clients = nil
	for _, s := range servers {
		if s.Command == "" {
			return fmt.Errorf("mcp_servers: %s: missing command", s)
		}
		a.clients = append(a.clients, mcp.NewClient(s))
	}
	if err := parseJSON(a.cfg.Agents, &a.subs); err != nil {
		return fmt.Errorf("agents: %w", err)
	}
	// show_ui comes last, where a small model remembers its long description best
	a.tools = slices.Concat(builtinTools(), alarmTools(), []Tool{recipeTool()}, homeTools(), []Tool{showUI()})
	for _, sub := range a.subs {
		if sub.Name == "" {
			return errors.New("agents: every sub-agent needs a name")
		}
		sub.clients = nil
		for _, s := range sub.Servers {
			sub.clients = append(sub.clients, mcp.NewClient(s))
		}
		a.tools = append(a.tools, a.subTool(sub))
	}
	slog.Info("Agent ready", "model", a.cfg.Model, "mcp", len(a.clients), "sub_agents", len(a.subs))
	return nil
}

// parseJSON decodes inline JSON or the file named by "@path"; empty input
// leaves v untouched.
func parseJSON(raw string, v any) error {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	data := []byte(raw)
	if path, ok := strings.CutPrefix(raw, "@"); ok {
		var err error
		if data, err = os.ReadFile(config.ExpandUser(path)); err != nil {
			return err
		}
	}
	return json.Unmarshal(data, v)
}

func (a *Assistant) allClients() []*mcp.Client {
	all := append([]*mcp.Client(nil), a.clients...)
	for _, sub := range a.subs {
		all = append(all, sub.clients...)
	}
	return all
}

// Start launches the MCP servers and warms up the model.
func (a *Assistant) Start(ctx context.Context) error {
	for _, c := range a.allClients() {
		if err := c.Start(ctx); err != nil {
			return err
		}
		slog.Info("MCP server started", "name", c.String(), "tools", len(c.Tools()))
	}
	go a.warm(ctx)
	return nil
}

// warm has the model read the system prompt and tools once, so a local
// server has them cached (seconds of work) before the first question.
func (a *Assistant) warm(ctx context.Context) {
	start := time.Now()
	params := a.params(messages{openai.SystemMessage(a.instructions(true)), openai.UserMessage("Hi")}, a.allTools())
	params.MaxTokens = openai.Int(1)
	if _, err := a.stream(ctx, params, nil, nil); err != nil {
		slog.Warn("Model warm-up failed", "err", err)
		return
	}
	slog.Info("Model warmed up", "took", time.Since(start).Round(time.Millisecond))
}

func (a *Assistant) allTools() []Tool { return merge(a.tools, mcpTools(a.clients)) }

func (a *Assistant) params(msgs messages, tools []Tool) openai.ChatCompletionNewParams {
	p := openai.ChatCompletionNewParams{Model: shared.ChatModel(a.cfg.Model), Messages: msgs}
	for _, t := range tools {
		p.Tools = append(p.Tools, t.Def())
	}
	if a.cfg.Reasoning && a.cfg.Thinking > 0 {
		p.SetExtraFields(map[string]any{"thinking_token_budget": a.cfg.Thinking})
	}
	if !a.cfg.Reasoning {
		p.ReasoningEffort = shared.ReasoningEffortNone
	}
	return p
}

// Stop ends the MCP servers.
func (a *Assistant) Stop() {
	for _, c := range a.allClients() {
		_ = c.Close()
	}
}

// Ask runs text through the agent and returns the whole answer.
func (a *Assistant) Ask(ctx context.Context, text string, env *Env) (string, error) {
	var sb strings.Builder
	err := a.Run(ctx, text, env, func(tok string) { sb.WriteString(tok) })
	return sb.String(), err
}

// Run answers text within env's conversation (none if nil), handing each token to emit as
// it streams. A failing model is reported by speaking failureMessage; only
// a cancelled ctx is an error.
func (a *Assistant) Run(ctx context.Context, text string, env *Env, emit func(string)) error {
	if env == nil {
		env = &Env{}
	}
	if emit == nil {
		emit = func(string) {}
	}
	if say, done := env.quiet(text); done {
		emit(say)
		return nil
	}
	if say, done := env.follow(ctx, text); done {
		if say != "" {
			emit(say)
		}
		env.remember(text, say)
		return nil
	}

	env.answer = answer{asked: text}
	var said strings.Builder
	speak := func(tok string) {
		if tok = markup.Replace(tok); tok != "" { // some models leave their markup in the answer
			env.heard = env.heard || strings.TrimSpace(tok) != ""
			said.WriteString(tok)
			emit(tok)
		}
	}
	msgs := messages{openai.SystemMessage(a.instructions(env.Screen != nil)), openai.UserMessage(env.context(text) + time.Now().Format(clockLine))}
	if err := a.complete(ctx, &msgs, a.allTools(), env, speak); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		slog.Error("Agent failed", "err", err)
		speak(failureMessage)
	} else if !env.heard { // never leave them in silence
		if env.drawn {
			speak("Here it is.")
		} else {
			speak(failureMessage)
		}
	}
	env.remember(text, said.String())
	return nil
}

// complete streams completions and runs tool calls until the model
// answers without one. With emit it also sees to it that the answer is spoken
// and that an order is carried out; a sub-agent has neither.
func (a *Assistant) complete(ctx context.Context, msgs *messages, tools []Tool, env *Env, emit func(string)) error {
	params := a.params(nil, tools)
	ordered := isOrder(env.asked) || env.pending
	env.pending = false
	refused, silent := 0, 0
	for range maxTurns {
		params.Messages = *msgs
		slog.Debug("LLM request", "model", a.cfg.Model, "messages", len(*msgs), "tools", len(tools))
		// An order that is answered without a tool has not been carried out,
		// whatever the answer says: hold it back and insist on one. Hold it
		// also after an opening, which words before more tools would repeat.
		insist := ordered && !env.acted
		say, held := emit, strings.Builder{}
		if emit != nil && (insist || env.heard) {
			say = func(tok string) { held.WriteString(tok) }
		}
		msg, err := a.stream(ctx, params, say, func(opening string) {
			if emit != nil && !env.heard && !strings.Contains(opening, "[") {
				emit(opening + "\n")
			}
		})
		if err != nil {
			return err
		}

		if len(msg.ToolCalls) == 0 {
			text := strings.TrimSpace(strings.ReplaceAll(markup.Replace(msg.Content), listen, ""))
			switch {
			case insist && asksBack(env.asked, text):
				env.pending = true
				if !strings.Contains(msg.Content, listen) {
					held.WriteString(" " + listen)
				}
			case insist && params.ToolChoice.OfAuto.Value != "required":
				slog.Info("Answered an order without a tool, asking again", "said", truncate(msg.Content, 120))
				params.ToolChoice.OfAuto = openai.String("required")
				continue
			case emit != nil && text == "" && !env.heard:
				if silent++; silent == 1 && !env.acted {
					slog.Info("Answered nothing, asking again")
					continue
				}
				return a.sayIt(ctx, msgs, emit)
			}
			if held.Len() > 0 {
				emit(held.String())
			}
			*msgs = append(*msgs, msg.ToParam())
			return nil
		}

		*msgs = append(*msgs, msg.ToParam())
		params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{}
		env.words, env.after, env.final = "", "", false
		for _, call := range msg.ToolCalls {
			env.Screen.Send(ui.Message{"t": "voice", "working": doing(call.Function.Name)})
			env.acted = env.acted || carriesOut(env.asked, call.Function.Name)
			result := a.call(ctx, tools, env, call.Function.Name, call.Function.Arguments)
			if strings.HasPrefix(result, "Error") {
				slog.Warn("Tool refused", "name", call.Function.Name, "why", truncate(result, 300))
				refused++
				if strings.HasPrefix(call.Function.Name, "show_") && refused <= 2 {
					// Naming the tool has the server hold the model to valid JSON
					params.ToolChoice = openai.ToolChoiceOptionFunctionToolChoice(openai.ChatCompletionNamedToolChoiceFunctionParam{Name: call.Function.Name})
				}
			}
			*msgs = append(*msgs, openai.ToolMessage(result, call.ID))
		}
		if emit == nil {
			continue
		}
		if len(msg.ToolCalls) == 1 {
			if words, done := env.outcome(insist); done {
				if words != "" {
					emit(words)
				}
				return nil
			}
		}
		if refused >= 3 {
			return a.sayIt(ctx, msgs, emit) // enough: say it instead
		}
	}
	return fmt.Errorf("max turns (%d) exceeded", maxTurns)
}

// outcome is what to say once a tool has done all there was to do; waiting
// for the model to say it takes seconds.
func (e *Env) outcome(order bool) (words string, done bool) {
	switch {
	case e.final && e.heard:
		return e.after, true
	case e.final, order && e.words != "" && !goesOn.MatchString(e.asked):
		return e.words, true
	}
	return "", false
}

// sayIt gets the words from a model that used its tools and then said nothing.
func (a *Assistant) sayIt(ctx context.Context, msgs *messages, emit func(string)) error {
	params := a.params(append(slices.Clone(*msgs), openai.UserMessage("[Now tell me the answer in one or two short spoken sentences.]")), nil)
	params.SetExtraFields(map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}})
	msg, err := a.stream(ctx, params, emit, nil)
	if err == nil {
		*msgs = append(*msgs, msg.ToParam())
	}
	return err
}

var aloud = regexp.MustCompile(`"aloud"\s*:\s*("(?:[^"\\]|\\.)+")`)

// stream makes one model call, emitting content as it arrives. early gets the
// "aloud" of a tool call as soon as it is written, long before the rest.
func (a *Assistant) stream(ctx context.Context, params openai.ChatCompletionNewParams, emit, early func(string)) (openai.ChatCompletionMessage, error) {
	start := time.Now()
	trace := slog.Default().Enabled(ctx, LevelTrace)
	var acc openai.ChatCompletionAccumulator
	var first time.Duration
	s := a.client.Chat.Completions.NewStreaming(ctx, params, a.opts...)
	for s.Next() {
		chunk := s.Current()
		acc.AddChunk(chunk)
		if len(chunk.Choices) == 0 {
			continue
		}
		delta := chunk.Choices[0].Delta
		if early != nil && len(delta.ToolCalls) > 0 && len(acc.Choices) > 0 && len(acc.Choices[0].Message.ToolCalls) > 0 {
			var s string
			if m := aloud.FindStringSubmatch(acc.Choices[0].Message.ToolCalls[0].Function.Arguments); m != nil && json.Unmarshal([]byte(m[1]), &s) == nil {
				slog.Debug("Speaks early", "after", time.Since(start).Round(time.Millisecond))
				early(s)
				early = nil
			}
		}
		if delta.Content != "" {
			if first == 0 {
				first = time.Since(start)
			}
			if emit != nil {
				emit(delta.Content)
			}
		}
		if trace { // the raw delta shows fields the SDK does not model, such as reasoning_content
			slog.Log(ctx, LevelTrace, "LLM chunk", "t", time.Since(start).Round(time.Millisecond), "delta", truncate(delta.RawJSON(), 300))
		}
	}
	if err := s.Err(); err != nil {
		return openai.ChatCompletionMessage{}, err
	}
	if len(acc.Choices) == 0 {
		return openai.ChatCompletionMessage{}, errors.New("empty completion")
	}
	msg := acc.Choices[0].Message
	slog.Debug("LLM response", "first_content", first.Round(time.Millisecond), "total", time.Since(start).Round(time.Millisecond),
		"finish", acc.Choices[0].FinishReason, "tool_calls", len(msg.ToolCalls), "content", truncate(msg.Content, 200))
	return msg, nil
}

// call runs one tool call and returns what the model should see.
func (a *Assistant) call(ctx context.Context, tools []Tool, env *Env, name, rawArgs string) (result string) {
	defer func() { // a tool that trips over odd arguments must not take the server down
		if p := recover(); p != nil {
			slog.Error("Tool crashed", "name", name, "args", rawArgs, "err", p, "stack", string(debug.Stack()))
			result = "Error: the tool failed"
		}
	}()
	i := slices.IndexFunc(tools, func(t Tool) bool { return t.Name == name })
	if i < 0 {
		return "Error: unknown tool '" + name + "'"
	}
	args, err := parseArgs(rawArgs)
	if err != nil {
		return "Error: " + err.Error()
	}
	slog.Debug("Tool call", "name", name, "args", rawArgs)
	out, err := tools[i].Run(ctx, env, args)
	if err != nil {
		slog.Error("Tool failed", "name", name, "err", err)
		if out == "" {
			return "Error: " + err.Error()
		}
	}
	return out
}

// merge concatenates tool lists, keeping the first tool of each name.
func merge(lists ...[]Tool) []Tool {
	var out []Tool
	seen := map[string]bool{}
	for _, list := range lists {
		for _, t := range list {
			if seen[t.Name] {
				slog.Warn("Duplicate tool name ignored", "name", t.Name)
				continue
			}
			seen[t.Name] = true
			out = append(out, t)
		}
	}
	return out
}

// mcpTools wraps the servers' current tools.
func mcpTools(clients []*mcp.Client) []Tool {
	var tools []Tool
	for _, c := range clients {
		for _, t := range c.Tools() {
			tools = append(tools, Tool{Name: t.Name, Description: t.Description, Parameters: t.InputSchema,
				Run: func(ctx context.Context, _ *Env, args Args) (string, error) { return c.Call(ctx, t.Name, args) }})
		}
	}
	return tools
}

// subTool exposes a sub-agent as a tool taking a single "input".
func (a *Assistant) subTool(sub *subAgent) Tool {
	return Tool{
		Name:        sub.Name,
		Description: sub.Description,
		Parameters:  schema([]string{"input"}, map[string]any{"input": prop("string", "The request for the "+sub.Name+" agent.")}),
		Run: func(ctx context.Context, _ *Env, args Args) (string, error) {
			msgs := messages{openai.SystemMessage(sub.Instructions), openai.UserMessage(args.String("input", ""))}
			if err := a.complete(ctx, &msgs, mcpTools(sub.clients), &Env{}, nil); err != nil {
				return "", err
			}
			if last := msgs[len(msgs)-1]; last.OfAssistant != nil {
				return last.OfAssistant.Content.OfString.Value, nil
			}
			return "", nil
		},
	}
}

func truncate(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "…"
	}
	return s
}
