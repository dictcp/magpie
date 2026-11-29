package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/provider"
)

type ollamaCloudRequest struct {
	path string
	body []byte
}

type ollamaCloudUpstream struct {
	mu       sync.Mutex
	requests []ollamaCloudRequest
	srv      *httptest.Server
}

func newOllamaCloudUpstream(t *testing.T, next func(int, string, []byte) (int, string, string)) *ollamaCloudUpstream {
	t.Helper()
	u := &ollamaCloudUpstream{}
	u.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.requests = append(u.requests, ollamaCloudRequest{path: r.URL.Path, body: append([]byte(nil), body...)})
		n := len(u.requests)
		u.mu.Unlock()
		status, contentType, reply := next(n, r.URL.Path, body)
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(u.srv.Close)
	return u
}

func (u *ollamaCloudUpstream) snapshot() []ollamaCloudRequest {
	u.mu.Lock()
	defer u.mu.Unlock()
	out := make([]ollamaCloudRequest, len(u.requests))
	for i, request := range u.requests {
		out[i] = ollamaCloudRequest{path: request.path, body: append([]byte(nil), request.body...)}
	}
	return out
}

func ollamaCloudServer(t *testing.T, up *ollamaCloudUpstream) *Server {
	t.Helper()
	return prevSandbox(t, provider.Provider{
		ID: "ollama-cloud", Name: "Ollama Cloud", Preset: "ollama-cloud", Key: "test-key",
		Models: []string{"m1"}, Chat: up.srv.URL + "/v1", Responses: up.srv.URL + "/v1",
	})
}

func ollamaCloudResponse(n int, output any) string {
	body, _ := json.Marshal(map[string]any{
		"id": fmt.Sprintf("resp_%d", n), "object": "response", "status": "completed", "output": output,
		"usage": map[string]int{"input_tokens": 3, "output_tokens": 1},
	})
	return string(body)
}

func ollamaCloudTextReply(n int) string {
	return ollamaCloudResponse(n, []any{map[string]any{
		"type": "message", "id": fmt.Sprintf("msg_%d", n), "role": "assistant",
		"content": []any{map[string]any{"type": "output_text", "text": fmt.Sprintf("cloud answer %d", n)}},
	}})
}

func ollamaCloudSSE(response string) string {
	created, _ := sjsonSet(response, "output", []any{})
	return "event: response.created\ndata: {\"type\":\"response.created\",\"response\":" + created + "}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + response + "}\n\n"
}

func ollamaCloudDefaultReply(n int, path string, body []byte) (int, string, string) {
	if path == "/v1/chat/completions" {
		return http.StatusOK, "application/json", `{"id":"chat_1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"chat answer"},"finish_reason":"stop"}]}`
	}
	response := ollamaCloudTextReply(n)
	if gjson.GetBytes(body, "stream").Bool() {
		return http.StatusOK, "text/event-stream", ollamaCloudSSE(response)
	}
	return http.StatusOK, "application/json", response
}

func ollamaCloudClientID(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Header().Get("Content-Type"), "event-stream") {
		return responseID(t, rec)
	}
	var id string
	if err := readSSE(bytes.NewReader(rec.Body.Bytes()), func(_, data string) error {
		if gjson.Get(data, "type").String() == "response.completed" {
			id = gjson.Get(data, "response.id").String()
		}
		return nil
	}); err != nil {
		t.Fatalf("read Responses stream: %v", err)
	}
	if id == "" {
		t.Fatalf("stream has no completed response id: %s", rec.Body.String())
	}
	return id
}

func ollamaCloudPrevNotFound(t *testing.T, rec *httptest.ResponseRecorder, id string) {
	t.Helper()
	var reply struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Param   string `json:"param"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil {
		t.Fatalf("decode error: %v: %s", err, rec.Body.String())
	}
	if rec.Code != http.StatusBadRequest || reply.Error.Type != "invalid_request_error" || reply.Error.Code != "previous_response_not_found" || reply.Error.Param != "previous_response_id" || !strings.Contains(reply.Error.Message, id) {
		t.Fatalf("unexpected previous response error: %d %s", rec.Code, rec.Body.String())
	}
}

func TestOllamaCloudResponsesRouteAndNativeReply(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream_%t", stream), func(t *testing.T) {
			up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
			s := ollamaCloudServer(t, up)
			streamField := ""
			if stream {
				streamField = `"stream":true,`
			}
			rec := askResponses(t, s, "", `{"model":"ollama-cloud/m1",`+streamField+`"input":"hello"}`)
			ollamaCloudClientID(t, rec)
			if stream && !strings.Contains(rec.Body.String(), `"type":"response.completed"`) {
				t.Fatalf("stream reply wasn't native Responses SSE: %s", rec.Body.String())
			}
			if !stream && gjson.GetBytes(rec.Body.Bytes(), "object").String() != "response" {
				t.Fatalf("reply wasn't a native Responses object: %s", rec.Body.String())
			}
			got := up.snapshot()
			if len(got) != 1 || got[0].path != "/v1/responses" {
				t.Fatalf("upstream requests: %+v; want one /v1/responses request", got)
			}
		})
	}
}

func TestOllamaCloudStatelessResponsesSendThreeWholeTurns(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream_%t", stream), func(t *testing.T) {
			up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
			s := ollamaCloudServer(t, up)
			var id string
			for turn := 1; turn <= 3; turn++ {
				streamField := ""
				if stream {
					streamField = `"stream":true,`
				}
				previous := ""
				if id != "" {
					previous = `"previous_response_id":"` + id + `",`
				}
				body := fmt.Sprintf(`{"model":"ollama-cloud/m1",%s%s"instructions":"instructions-%d","input":"user turn %d"}`, streamField, previous, turn, turn)
				rec := askResponses(t, s, "", body)
				id = ollamaCloudClientID(t, rec)

				requests := up.snapshot()
				if len(requests) != turn {
					t.Fatalf("turn %d made %d upstream calls, want %d", turn, len(requests), turn)
				}
				request := requests[turn-1]
				if request.path != "/v1/responses" {
					t.Fatalf("turn %d used %s", turn, request.path)
				}
				if gjson.GetBytes(request.body, "instructions").String() != fmt.Sprintf("instructions-%d", turn) {
					t.Fatalf("turn %d has stale instructions: %s", turn, request.body)
				}
				if gjson.GetBytes(request.body, "previous_response_id").Exists() {
					t.Fatalf("turn %d sent previous_response_id: %s", turn, request.body)
				}
				at := -1
				for i := 1; i <= turn; i++ {
					for _, item := range []string{fmt.Sprintf("user turn %d", i), fmt.Sprintf("cloud answer %d", i)} {
						if i == turn && strings.HasPrefix(item, "cloud answer ") {
							continue // the current reply has no place in its own request
						}
						if count := strings.Count(string(request.body), item); count != 1 {
							t.Fatalf("turn %d contains %q %d times: %s", turn, item, count, request.body)
						}
						index := strings.Index(string(request.body), item)
						if index <= at {
							t.Fatalf("turn %d history is out of order at %q: %s", turn, item, request.body)
						}
						at = index
					}
				}
			}
			if len(up.snapshot()) != 3 {
				t.Fatalf("got %d upstream calls, want exactly three", len(up.snapshot()))
			}
		})
	}
}

func TestOllamaCloudUnknownPreviousResponseIsNotForwarded(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"first"}`))
	before := len(up.snapshot())
	const missing = "resp_missing"
	rec := askResponses(t, s, "", `{"model":"ollama-cloud/m1","previous_response_id":"`+missing+`","input":"next"}`)
	ollamaCloudPrevNotFound(t, rec, missing)
	if got := len(up.snapshot()); got != before {
		t.Fatalf("unknown id reached upstream: calls increased from %d to %d", before, got)
	}
}

func TestOllamaCloudKnownPreviousResponseWithEmptyInput(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	id := responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"remember this"}`))
	responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","previous_response_id":"`+id+`","input":[]}`))
	requests := up.snapshot()
	if len(requests) != 2 || gjson.GetBytes(requests[1].body, "previous_response_id").Exists() {
		t.Fatalf("empty-input continuation request: %+v", requests)
	}
	if !strings.Contains(string(requests[1].body), "remember this") || !strings.Contains(string(requests[1].body), "cloud answer 1") {
		t.Fatalf("empty input did not expand prior history: %s", requests[1].body)
	}
}

func TestOllamaCloudUnknownPreviousResponseWithUnreadableInput(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	for _, tc := range []struct {
		name, input string
	}{
		{"missing", ""},
		{"null", `,"input":null`},
		{"unreadable", `,"input":{"unexpected":"object"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id := "resp_unknown_" + tc.name
			body := `{"model":"ollama-cloud/m1","previous_response_id":"` + id + `"` + tc.input + `}`
			rec := askResponses(t, s, "", body)
			ollamaCloudPrevNotFound(t, rec, id)
			if got := len(up.snapshot()); got != 0 {
				t.Fatalf("unreadable input was forwarded in %d calls", got)
			}
		})
	}
	for _, input := range []string{
		`"input":"valid string"`,
		`"input":[{"type":"message","role":"user","content":"valid list"}]`,
	} {
		responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1",`+input+`}`))
	}
	if got := len(up.snapshot()); got != 2 {
		t.Fatalf("valid string/list requests made %d upstream calls, want two", got)
	}
}

func TestOllamaCloudStoreFalseContinuationIsNotKept(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	first := responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"first turn"}`))
	second := responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","store":false,"previous_response_id":"`+first+`","input":"second turn"}`))
	requests := up.snapshot()
	if len(requests) != 2 || gjson.GetBytes(requests[1].body, "previous_response_id").Exists() || !strings.Contains(string(requests[1].body), "first turn") {
		t.Fatalf("store:false continuation was not expanded: %+v", requests)
	}
	ollamaCloudPrevNotFound(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","previous_response_id":"`+second+`","input":"third turn"}`), second)
	if got := len(up.snapshot()); got != 2 {
		t.Fatalf("store:false reply was sent upstream again: %d calls", got)
	}
}

func TestOllamaCloudHistoryKeepsToolsImagesAndCurrentInstructions(t *testing.T) {
	up := newOllamaCloudUpstream(t, func(n int, path string, body []byte) (int, string, string) {
		if n == 1 {
			response := ollamaCloudResponse(n, []any{map[string]any{
				"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{}",
			}})
			return http.StatusOK, "application/json", response
		}
		return ollamaCloudDefaultReply(n, path, body)
	})
	s := ollamaCloudServer(t, up)
	first := responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","instructions":"old instructions","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"inspect this image"},{"type":"input_image","image_url":"data:image/png;base64,YWJj"}]}]}`))
	responseID(t, askResponses(t, s, "", `{"model":"ollama-cloud/m1","instructions":"current instructions","previous_response_id":"`+first+`","tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}}],"input":[{"type":"function_call_output","call_id":"call_1","output":"tool result"},{"type":"message","role":"user","content":"continue"}]}`))
	requests := up.snapshot()
	if len(requests) != 2 {
		t.Fatalf("got %d upstream calls", len(requests))
	}
	body := string(requests[1].body)
	for _, want := range []string{"inspect this image", "data:image/png;base64,YWJj", `"type":"function_call"`, `"type":"function_call_output"`, "call_1", "lookup", "tool result", "continue"} {
		if !strings.Contains(body, want) {
			t.Fatalf("expanded history lost %q: %s", want, body)
		}
	}
	if gjson.GetBytes(requests[1].body, "instructions").String() != "current instructions" || strings.Contains(body, "old instructions") {
		t.Fatalf("history did not retain only current instructions: %s", body)
	}
	if gjson.GetBytes(requests[1].body, "previous_response_id").Exists() {
		t.Fatalf("history request retained previous_response_id: %s", body)
	}
}

func TestOllamaCloudUnsupportedResponsesControls(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	for _, tc := range []struct {
		field, value string
		wantOK       bool
	}{
		{field: "conversation", value: `"active-conversation"`},
		{field: "conversation", value: `{"id":"active-conversation"}`},
		{field: "truncation", value: `"auto"`},
		{field: "truncation", value: `"disabled"`, wantOK: true},
	} {
		t.Run(tc.field+"/"+strings.Trim(tc.value, `"{}`), func(t *testing.T) {
			rec := askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"hello","`+tc.field+`":`+tc.value+`}`)
			if tc.wantOK {
				ollamaCloudClientID(t, rec)
				requests := up.snapshot()
				if len(requests) != 1 {
					t.Fatalf("disabled truncation made %d upstream calls, want one", len(requests))
				}
				return
			}
			var reply struct {
				Error struct {
					Message string `json:"message"`
					Type    string `json:"type"`
					Param   string `json:"param"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &reply); err != nil {
				t.Fatalf("decode error: %v: %s", err, rec.Body.String())
			}
			if rec.Code != http.StatusBadRequest || reply.Error.Type != "invalid_request_error" || reply.Error.Code != "unsupported_parameter" || reply.Error.Param != tc.field || !strings.Contains(reply.Error.Message, tc.field) {
				t.Fatalf("unexpected %s error: %d %s", tc.field, rec.Code, rec.Body.String())
			}
			if got := len(up.snapshot()); got != 0 {
				t.Fatalf("unsupported control reached upstream in %d calls", got)
			}
		})
	}
	for _, controls := range []string{
		`"conversation":null,"truncation":null`,
		`"conversation":""`,
		`"conversation":{},"truncation":null`,
	} {
		up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
		s := ollamaCloudServer(t, up)
		rec := askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"hello",`+controls+`}`)
		ollamaCloudClientID(t, rec)
		requests := up.snapshot()
		if len(requests) != 1 {
			t.Fatalf("null/empty controls made %d upstream calls, want one", len(requests))
		}
	}
}

func TestOllamaCloudChatStillUsesChat(t *testing.T) {
	up := newOllamaCloudUpstream(t, ollamaCloudDefaultReply)
	s := ollamaCloudServer(t, up)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"ollama-cloud/m1","messages":[{"role":"user","content":"hello"}]}`))
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || gjson.GetBytes(rec.Body.Bytes(), "object").String() != "chat.completion" {
		t.Fatalf("Chat reply: %d %s", rec.Code, rec.Body.String())
	}
	got := up.snapshot()
	if len(got) != 1 || got[0].path != "/v1/chat/completions" {
		t.Fatalf("Chat request routed elsewhere: %+v", got)
	}
}

func TestOllamaCloudCustomToolRefusalIsTranslated(t *testing.T) {
	up := newOllamaCloudUpstream(t, func(n int, path string, body []byte) (int, string, string) {
		if n == 1 {
			return http.StatusBadRequest, "application/json", `{"error":{"message":"Unsupported custom tool: 'exec'."}}`
		}
		tool := gjson.GetBytes(body, "tools.0")
		if tool.Get("type").String() != "function" || tool.Get("name").String() != "exec" || !tool.Get("parameters.properties.input").Exists() {
			t.Fatalf("custom tool wasn't translated to a function: %s", body)
		}
		if !gjson.GetBytes(body, "stream").Bool() {
			t.Fatalf("translated ask wasn't streamed: %s", body)
		}
		// the translated ask is always streamed (translate asks the
		// upstream streamed and gives the client one body)
		call := `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":"{\"input\":\"printf OK\"}"}`
		response := `{"id":"resp_` + fmt.Sprint(n) + `","status":"completed","output":[` + call + `],"usage":{"input_tokens":3,"output_tokens":1}}`
		return http.StatusOK, "text/event-stream", sse(
			`data: {"type":"response.created","response":{"id":"resp_`+fmt.Sprint(n)+`","status":"in_progress","output":[]}}`,
			`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":""}}`,
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"input\":\"printf OK\"}"}`,
			`data: {"type":"response.output_item.done","output_index":0,"item":`+call+`}`,
			`data: {"type":"response.completed","response":`+response+`}`)
	})
	s := ollamaCloudServer(t, up)
	rec := askResponses(t, s, "", `{"model":"ollama-cloud/m1","input":"Run exec","tools":[{"type":"custom","name":"exec","description":"Run a command","format":{"type":"text"}}]}`)
	if rec.Code != http.StatusOK || gjson.GetBytes(rec.Body.Bytes(), "output.0.type").String() != "custom_tool_call" || gjson.GetBytes(rec.Body.Bytes(), "output.0.input").String() != "printf OK" {
		t.Fatalf("custom tool reply: %d %s", rec.Code, rec.Body.String())
	}
	if got := up.snapshot(); len(got) != 2 || got[0].path != "/v1/responses" || got[1].path != "/v1/responses" {
		t.Fatalf("custom tool fallback requests: %+v", got)
	}
}
