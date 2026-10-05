//! The playground page served at `GET /`.
//!
//! A single self-contained HTML file with a tabbed example for every endpoint.
//! The page is rendered from the `API_KEY` the server was started with, so the
//! browser never has to know how the key is stored: the HTML carries it, the
//! fetches go to relative URLs, and nothing leaves the machine.

/// Escape the key as a JSON string so quotes and unicode survive the page.
fn key_literal(api_key: &str) -> String {
    serde_json::to_string(api_key).unwrap_or_else(|_| "\"\"".to_owned())
}

/// The page `GET /` serves, with the key already embedded.
const TEMPLATE: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local Decisions · playground</title>
<style>
  /* Data-Dense Utilitarian: compact spacing, visible gridlines, 2px radii,
     cool-neutral surfaces, one restrained blue reserved for action. */
  :root {
    --bg: #f1f0eb;          /* base-100, closely spaced cool off-white */
    --surface: #fafaf7;     /* working panels sit a half-step above */
    --field: #ffffff;       /* inputs read as data entry zones */
    --line: #ced3d7;        /* gridlines */
    --line-strong: #9aa3ab; /* structural separators */
    --text: #21272d;
    --muted: #5f6870;
    --accent: #2e5e9e;      /* subdued analytical blue */
    --accent-hover: #27528a;
    --accent-ink: #ffffff;
    --ok: #1a7f37;
    --err: #c22f2f;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 13px/1.45 var(--sans);
    font-variant-numeric: tabular-nums;
  }
  header {
    padding: 10px 16px; border-bottom: 1px solid var(--line-strong);
    background: var(--surface);
  }
  h1 { margin: 0; font-size: 13px; font-weight: 600; letter-spacing: .02em; }
  h1 span { color: var(--muted); font-weight: 400; }
  header p { margin: 2px 0 0; color: var(--muted); font-size: 11.5px; }
  main { max-width: 1020px; margin: 0 auto; padding: 10px 16px 48px; }
  nav.tabs {
    display: flex; margin-bottom: 10px; flex-wrap: wrap; width: max-content;
    border: 1px solid var(--line-strong); border-radius: 2px;
    background: var(--surface);
  }
  nav.tabs button {
    font: 600 11.5px/1 var(--sans); letter-spacing: .05em; text-transform: uppercase;
    padding: 7px 12px; border: none; border-right: 1px solid var(--line-strong);
    background: transparent; color: var(--muted); cursor: pointer;
  }
  nav.tabs button:last-child { border-right: none; }
  nav.tabs button[aria-selected="true"] {
    color: var(--accent-ink); background: var(--accent);
  }
  section.panel {
    display: none; border: 1px solid var(--line); border-radius: 2px;
    background: var(--surface); padding: 10px 12px 12px;
  }
  section.panel.active { display: block; }
  label {
    display: block; font: 600 10.5px/1.2 var(--sans); color: var(--muted);
    text-transform: uppercase; letter-spacing: .08em; margin: 10px 0 4px;
  }
  textarea, input[type="number"] {
    width: 100%; background: var(--field); color: var(--text);
    border: 1px solid var(--line); border-radius: 2px;
    font: 12px/1.5 var(--mono);
    padding: 6px 8px; resize: vertical;
  }
  textarea { min-height: 72px; }
  textarea:focus, input:focus {
    outline: none; border-color: var(--accent);
    box-shadow: inset 0 0 0 1px var(--accent);
  }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
         margin-top: 10px; }
  .row.presets { margin-top: 6px; }
  button.go {
    font: 600 11.5px/1 var(--sans); letter-spacing: .06em; text-transform: uppercase;
    padding: 6px 14px; border-radius: 2px; border: 1px solid var(--accent);
    background: var(--accent); color: var(--accent-ink); cursor: pointer;
  }
  button.go:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
  button.go:disabled { opacity: .55; cursor: wait; }
  button.pill {
    font: 11px/1 var(--sans); padding: 4px 10px; border-radius: 2px;
    border: 1px solid var(--line-strong); background: var(--surface); color: var(--muted);
    cursor: pointer;
  }
  button.pill:hover { color: var(--accent); border-color: var(--accent); }
  .status { font: 11px/1.4 var(--mono); color: var(--muted); }
  .status.ok { color: var(--ok); }
  .status.err { color: var(--err); }
  pre.out {
    background: var(--field); border: 1px solid var(--line); border-radius: 2px;
    padding: 8px 10px; font: 12px/1.5 var(--mono);
    overflow: auto; min-height: 40px; white-space: pre-wrap; margin: 10px 0 0;
  }
  footer {
    border-top: 1px solid var(--line-strong); padding: 8px 16px;
    background: var(--surface);
    color: var(--muted); font-size: 11.5px;
  }
  footer code { font-family: var(--mono); font-size: 11px; }
</style>
</head>
<body>
<header>
  <h1>Local Decisions <span>· GLiNER2.5-Decide playground</span></h1>
  <p class="meta">Runs on this machine. Calls go to <code>__ORIGIN__</code> with
     <code>X-Api-Key</code> already set — the key this server started with.</p>
</header>
<main>
  <nav class="tabs" role="tablist">
    <button role="tab" aria-selected="true" data-tab="classify">classify_text</button>
    <button role="tab" aria-selected="false" data-tab="batch">batch_classify_text</button>
    <button role="tab" aria-selected="false" data-tab="extract">extract</button>
  </nav>

  <section class="panel active" data-panel="classify">
    <label for="classify-text">Text</label>
    <textarea id="classify-text">Battery dies before lunch, but the keyboard and the screen are the best I have used on a laptop.</textarea>
    <div class="row presets">
      <button class="pill" data-example="good">good example</button>
      <button class="pill" data-example="bad">bad example (inverted)</button>
    </div>
    <label for="classify-tasks">tasks</label>
    <textarea id="classify-tasks">{
  "sentiment": ["positive", "negative", "mixed", "neutral"],
  "aspects": {
    "labels": ["battery", "keyboard", "screen", "camera", "price", "support"],
    "multi_label": true,
    "cls_threshold": 0.4
  }
}</textarea>
    <div class="row">
      <button class="go" id="classify-go">Send</button>
      <span class="status" id="classify-status"></span>
    </div>
    <pre class="out" id="classify-out">Press Send to score both heads in one pass.</pre>
  </section>

  <section class="panel" data-panel="batch">
    <label for="batch-texts">texts</label>
    <textarea id="batch-texts">[
  "Payroll file has to be corrected before the 5pm cutoff or the whole company is paid late.",
  "I finished it in two nights. The ending is earned, the middle drags, and I would still hand it to a friend."
]</textarea>
    <div class="row presets">
      <button class="pill" data-example="good">good example</button>
      <button class="pill" data-example="bad">bad example (inverted)</button>
    </div>
    <label for="batch-tasks">tasks</label>
    <textarea id="batch-tasks">{
  "urgency": ["0", "1", "2", "3", "4", "5"]
}</textarea>
    <div class="row">
      <button class="go" id="batch-go">Send</button>
      <span class="status" id="batch-status"></span>
    </div>
    <pre class="out" id="batch-out">Press Send to classify every text in order.</pre>
  </section>

  <section class="panel" data-panel="extract">
    <label for="extract-text">Text</label>
    <textarea id="extract-text">the tool costs 2000 and you need to pay taxes of 210</textarea>
    <div class="row presets">
      <button class="pill" data-example="good">good example</button>
      <button class="pill" data-example="bad">bad example (inverted)</button>
    </div>
    <label for="extract-props">properties</label>
    <textarea id="extract-props">["taxes", "costs"]</textarea>
    <label for="extract-threshold">threshold — span score cutoff, 0 to 1, blank for default</label>
    <input type="number" id="extract-threshold" min="0" max="1" step="0.05" placeholder="0.5">
    <div class="row">
      <button class="go" id="extract-go">Send</button>
      <span class="status" id="extract-status"></span>
    </div>
    <pre class="out" id="extract-out">Press Send to extract values from the text.</pre>
  </section>
</main>
<footer>POST bodies mirror <code>gliner2</code>: <code>classify_text</code>,
<code>batch_classify_text</code>, <code>extract_json</code>. Malformed bodies are
answered with <code>400</code> and a message, never with a guess.</footer>

<script>
(function () {
  "use strict";

  var KEY = __KEY__;
  var tabs = document.querySelectorAll("nav.tabs button");
  var panels = document.querySelectorAll("section.panel");

  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () {
      tabs.forEach(function (t) { t.setAttribute("aria-selected", "false"); });
      tab.setAttribute("aria-selected", "true");
      panels.forEach(function (panel) {
        panel.classList.toggle("active", panel.dataset.panel === tab.dataset.tab);
      });
    });
  });

  function parsed(id) {
    var value = document.getElementById(id).value;
    if (!value.trim()) throw new Error(id + " is empty");
    return JSON.parse(value);
  }

  function text(id) {
    return document.getElementById(id);
  }

  // The first text of each tab, plus the same sentences inverted into a
  // negative counterpart so the opposite reading can be checked too.
  var EXAMPLES = {
    classify: {
      good: "Battery dies before lunch, but the keyboard and the screen are the best I have used on a laptop.",
      bad: "Battery lasts all week on one charge, but the keyboard and the screen are the worst I have used on a laptop."
    },
    batch: {
      good: [
        "Payroll file has to be corrected before the 5pm cutoff or the whole company is paid late.",
        "I finished it in two nights. The ending is earned, the middle drags, and I would still hand it to a friend."
      ],
      bad: [
        "Payroll file needs no corrections and the whole company is paid well before the 5pm cutoff.",
        "I still have not finished it after a month. The ending is unearned, the middle drags, and I would not hand it to anyone."
      ]
    },
    extract: {
      good: "the tool costs 2000 and you need to pay taxes of 210",
      bad: "the tool is free and there are no taxes to pay on it"
    }
  };

  document.querySelectorAll("button.pill").forEach(function (pill) {
    pill.addEventListener("click", function () {
      var panel = pill.closest("section.panel");
      var target = document.getElementById(panel.dataset.panel + "-text");
      var value = EXAMPLES[panel.dataset.panel][pill.dataset.example];
      target.value = typeof value === "string" ? value : JSON.stringify(value, null, 2);
      target.focus();
    });
  });

  var handlers = {
    classify: function () {
      return {
        text: text("classify-text").value,
        tasks: parsed("classify-tasks"),
        include_confidence: true
      };
    },
    batch: function () {
      return {
        texts: parsed("batch-texts"),
        tasks: parsed("batch-tasks"),
        include_confidence: true
      };
    },
    extract: function () {
      var body = {
        text: text("extract-text").value,
        properties: parsed("extract-props")
      };
      var threshold = parseFloat(document.getElementById("extract-threshold").value);
      if (!isNaN(threshold)) body.threshold = threshold;
      return body;
    }
  };

  function wire(name, path, build) {
    var go = document.getElementById(name + "-go");
    var out = document.getElementById(name + "-out");
    var status = document.getElementById(name + "-status");

    go.addEventListener("click", function () {
      var body;
      try {
        body = build();
      } catch (error) {
        status.textContent = "check the JSON: " + error.message;
        status.className = "status err";
        return;
      }
      go.disabled = true;
      status.textContent = "deciding…";
      status.className = "status";
      out.textContent = "…";
      fetch(path, {
        method: "POST",
        headers: { "content-type": "application/json", "X-Api-Key": KEY },
        body: JSON.stringify(body)
      }).then(function (response) {
        return response.json().then(function (data) {
          return { status: response.status, data: data };
        });
      }).then(function (result) {
        out.textContent = JSON.stringify(result.data, null, 2);
        status.textContent = "HTTP " + result.status;
        status.className = "status " + (result.status < 400 ? "ok" : "err");
      }).catch(function (error) {
        out.textContent = String(error);
        status.textContent = "request failed";
        status.className = "status err";
      }).finally(function () {
        go.disabled = false;
      });
    });
  }

  wire("classify", "/v1/classify_text", handlers.classify);
  wire("batch", "/v1/batch_classify_text", handlers.batch);
  wire("extract", "/v1/extract", handlers.extract);
})();
</script>
</body>
</html>
"#;

/// Fill the two markers the page cannot know at compile time.
///
/// Serving raw HTML with a templating crate would be a new dependency for two
/// substitutions, so the template is split and joined instead; the data never
/// contains `</script>`, and `key_literal` JS-string-escapes the key.
fn filled(api_key: &str, origin: &str) -> String {
    let (head, tail) = TEMPLATE
        .split_once("__ORIGIN__")
        .expect("playground template carries an origin marker");
    let (middle, tail) = tail
        .split_once("__KEY__")
        .expect("playground template carries a key marker");
    format!("{head}{origin}{middle}{}{tail}", key_literal(api_key))
}

/// The page `GET /` serves, with `API_KEY` already injected.
pub fn page(api_key: &str, origin: &str) -> String {
    filled(api_key, origin)
}

#[cfg(test)]
mod tests {
    use super::page;

    #[test]
    fn key_is_embedded_as_a_json_string() {
        let html = page("s3crét \"quoted\"", "http://127.0.0.1:8080");
        assert!(
            html.contains(r#"var KEY = "s3crét \"quoted\"";"#),
            "key not injected: {html}"
        );
    }

    #[test]
    fn markers_are_gone_and_origin_is_set() {
        let html = page("k", "http://127.0.0.1:8123");
        assert!(!html.contains("__ORIGIN__") && !html.contains("__KEY__"));
        assert!(html.contains("http://127.0.0.1:8123"), "{html}");
    }

    #[test]
    fn bad_example_is_offered_next_to_the_good_one() {
        let html = page("k", "http://127.0.0.1:8080");
        assert!(html.contains("bad example (inverted)"), "{html}");
        assert!(
            html.contains("the keyboard and the screen are the worst I have used"),
            "inverted classify example missing: {html}"
        );
    }
}
