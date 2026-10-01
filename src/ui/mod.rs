use maud::{DOCTYPE, Markup, html};

use crate::decisions::DecisionResponse;

pub(crate) const CSS: &str = include_str!("../../static/app.css");
pub(crate) const HTMX: &str = include_str!("../../static/htmx.min.js");

pub(crate) fn page() -> Markup {
    html! {
        (DOCTYPE)
        html lang="en" {
            head {
                meta charset="utf-8";
                meta name="viewport" content="width=device-width, initial-scale=1";
                meta name="theme-color" content="#101317";
                title { "Local Decisions" }
                link rel="stylesheet" href="/app.css";
                script src="/htmx.min.js" {}
            }
            body {
                main class="shell" {
                    header class="hero" {
                        p class="eyebrow" { span class="status-dot" {} "LOCAL DECISION LAB" }
                        h1 { "Make a decision." }
                        p class="intro" {
                            "Try the local engine with a support request, a sentiment check, or your own choices."
                        }
                    }
                    section class="workspace" aria-label="Decision tester" {
                        div class="section-heading" {
                            div {
                                p class="step" { "01 / INPUT" }
                                h2 { "What should we decide?" }
                            }
                            span class="local-badge" { span class="status-dot" {} "STAYS LOCAL" }
                        }
                        form class="form-card"
                            hx-post="/decide/ui"
                            hx-target="#result"
                            hx-swap="innerHTML"
                            hx-sync="this:replace" {
                            div class="field-row" {
                                div class="field" {
                                    label for="decision" { "Decision type" }
                                    select id="decision" name="decision" {
                                        option value="support_route" selected { "Support route" }
                                        option value="sentiment" { "Sentiment" }
                                        option value="urgency" { "Urgency" }
                                        option value="classify" { "Custom choices" }
                                    }
                                }
                                div class="field" {
                                    label for="options" { "Your choices" }
                                    input id="options" name="options" placeholder="billing, technical, sales";
                                    p class="field-hint" { "Optional · comma-separated for custom choices" }
                                }
                            }
                            div class="field" {
                                label for="input" { "Input text" }
                                textarea id="input" name="input" required rows="6"
                                    placeholder="Example: I was charged twice for my subscription. Please refund one payment." {}
                                p class="field-hint" { "Try different wording to compare how each decision type behaves." }
                            }
                            div class="form-footer" {
                                p class="privacy-note" { "↳ Processed on this machine" }
                                button type="submit" class="submit-button" {
                                    span class="button-label" { "Run decision" }
                                    span class="button-loading" { "Deciding…" }
                                    span class="button-arrow" { "→" }
                                }
                            }
                        }
                        div id="result" class="result-slot" aria-live="polite" {
                            (empty_result())
                        }
                    }
                    footer { "LOCAL DECISIONS" span { "·" } "STRUCTURED OUTPUT, NO CHAT" }
                }
            }
        }
    }
}

fn empty_result() -> Markup {
    html! {
        div class="empty-result" {
            span class="empty-icon" { "↳" }
            div {
                p class="empty-title" { "Your result will appear here" }
                p class="empty-copy" { "Choose a decision type and enter some text to get started." }
            }
        }
    }
}

pub(crate) fn result_markup(result: &DecisionResponse) -> Markup {
    let value = result
        .value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| result.value.to_string());
    let engine = "LAYA MODEL";
    html! {
        section class="decision-result" {
            div class="result-topline" {
                p class="step" { "02 / DECISION" }
                span class="engine-tag" { span class="status-dot" {} (engine) }
            }
            p class="result-type" { (result.decision.replace('_', " ")) }
            p class="result-value" { (value) }
            div class="confidence-row" {
                div class="confidence-track" {
                    span style=(format!("width: {:.0}%", result.confidence.clamp(0.0, 1.0) * 100.0)) {}
                }
                span class="confidence-value" { (format!("{:.0}%", result.confidence * 100.0)) }
                span class="confidence-label" { "model confidence" }
            }
            p class="explanation" { (result.explanation) }
        }
    }
}

pub(crate) fn error_markup(error: &str) -> Markup {
    html! {
        section class="decision-result error-result" {
            p class="step" { "INPUT NEEDED" }
            p class="error-message" { (error) }
        }
    }
}
