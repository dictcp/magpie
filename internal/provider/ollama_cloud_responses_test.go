package provider

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/yetone/magpie/internal/catalog"
)

const ollamaCloudOpenAIURL = "https://ollama.com/v1"

func TestOllamaCloudPresetNativeEndpoints(t *testing.T) {
	detectHome(t)
	catalog.Reset()
	t.Cleanup(catalog.Reset)

	pr := Preset("ollama-cloud")
	if pr == nil || pr.Chat != ollamaCloudOpenAIURL || pr.Responses != ollamaCloudOpenAIURL || pr.Anthropic != "https://ollama.com" {
		t.Fatalf("Ollama Cloud preset endpoints: %+v", pr)
	}

	p, err := FromPreset("ollama-cloud")
	if err != nil {
		t.Fatal(err)
	}
	if p.Chat != ollamaCloudOpenAIURL || p.Responses != ollamaCloudOpenAIURL || p.Anthropic != "https://ollama.com" {
		t.Fatalf("FromPreset endpoints: %+v", p)
	}

	const model = "deepseek-v4.1-flash"
	e := Entry{ID: "ollama-cloud/" + model, Model: model, Provider: &p}
	want := []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"}
	if got := NativeEndpoints(e); !slices.Equal(got, want) {
		t.Errorf("NativeEndpoints = %v, want %v", got, want)
	}
	if got := p.Native(model); got != Chat {
		t.Errorf("Native(%s) = %q, want Chat", model, got)
	}
	if got := PreferredEndpoint(e, nil); got != "/v1/chat/completions" {
		t.Errorf("PreferredEndpoint = %q, want /v1/chat/completions", got)
	}
}

func TestOllamaCloudSavedProviderBackfillsResponses(t *testing.T) {
	detectHome(t)

	legacy := file{Providers: []Provider{{
		ID: "ollama-cloud", Name: "Ollama Cloud", Preset: "ollama-cloud",
		Chat: ollamaCloudOpenAIURL, Anthropic: "https://ollama.com", Key: "sk-test",
	}}}
	body, err := json.Marshal(legacy)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(Path()), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(Path(), body, 0o600); err != nil {
		t.Fatal(err)
	}

	p, err := Find("ollama-cloud")
	if err != nil {
		t.Fatal(err)
	}
	if p.Responses != ollamaCloudOpenAIURL {
		t.Fatalf("saved provider Responses = %q, want %q", p.Responses, ollamaCloudOpenAIURL)
	}
}

func TestOllamaCloudResponsesBackfillPreservesCustomEndpoints(t *testing.T) {
	for _, tc := range []struct {
		name      string
		preset    string
		chat      string
		responses string
	}{
		{name: "custom chat URL", preset: "ollama-cloud", chat: "https://relay.example/v1"},
		{name: "custom responses URL", preset: "ollama-cloud", chat: ollamaCloudOpenAIURL, responses: "https://relay.example/v1"},
		{name: "unrelated preset", preset: "openai", chat: ollamaCloudOpenAIURL},
		{name: "custom provider", chat: ollamaCloudOpenAIURL},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := normalize(Provider{ID: "provider", Preset: tc.preset, Chat: tc.chat, Responses: tc.responses})
			if p.Chat != tc.chat || p.Responses != tc.responses {
				t.Errorf("endpoints after normalization: Chat=%q Responses=%q; want Chat=%q Responses=%q",
					p.Chat, p.Responses, tc.chat, tc.responses)
			}
		})
	}
}

func TestResponsesStateless(t *testing.T) {
	for _, tc := range []struct {
		name      string
		preset    string
		responses string
		want      bool
	}{
		{name: "Cloud preset at real URL", preset: "ollama-cloud", responses: ollamaCloudOpenAIURL, want: true},
		{name: "Cloud preset with proxy URL", preset: "ollama-cloud", responses: "https://proxy.example/v1", want: true},
		{name: "Cloud preset with custom URL", preset: "ollama-cloud", responses: "https://custom.example/responses", want: true},
		{name: "Cloud preset with loopback URL", preset: "ollama-cloud", responses: "http://127.0.0.1:11434/v1", want: true},
		{name: "custom provider uppercase Ollama host", responses: "HTTPS://OLLAMA.COM/v1", want: true},
		{name: "custom provider Ollama host with port", responses: "https://ollama.com:443/v1", want: true},
		{name: "empty Responses URL", preset: "ollama-cloud", want: false},
		{name: "unrelated relay", responses: "https://relay.example/v1"},
		{name: "lookalike hostname", responses: "https://ollama.com.evil/v1"},
		{name: "malformed URL", responses: "https://[::1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := Provider{Preset: tc.preset, Responses: tc.responses}
			if got := p.ResponsesStateless(); got != tc.want {
				t.Errorf("ResponsesStateless() = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestOllamaCloudResponsesSocketFallsBackToHTTP(t *testing.T) {
	p := Provider{ID: "ollama-cloud", Key: "test-key", Responses: ollamaCloudOpenAIURL}
	if got := p.SocketMode(); got != SocketAuto {
		t.Fatalf("SocketMode() = %q, want the relay's HTTP-fallback mode", got)
	}
	req, err := http.NewRequestWithContext(p.Via(t.Context()), "POST", ollamaCloudOpenAIURL+"/responses", nil)
	if err != nil {
		t.Fatal(err)
	}
	ok, shun := SocketTurn(req)
	if !ok || !shun || !SocketRelay(req) {
		t.Fatalf("SocketTurn = %t, shun %t, relay %t; want a relay whose refused socket falls back to HTTP", ok, shun, SocketRelay(req))
	}
}
