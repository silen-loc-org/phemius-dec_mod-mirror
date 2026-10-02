//! The actix-web surface of the PDF extractor.
//!
//! One POST route, PDF bytes in, JSON out. The wire contract:
//!
//! | | |
//! | --- | --- |
//! | Request | raw PDF bytes, `Content-Type: application/pdf` |
//! | `200` | `{"markdown": "...", "page_count": 3, "title": ..., "incomplete": false, "warnings": [...]}` |
//! | `400` | not a PDF, encrypted, or damaged beyond recovery |
//! | `413` | upload larger than [`crate::pdf::Options::max_bytes`] |
//! | `422` | the PDF parsed but has no text (a scan) |
//! | `500` | extraction failed unexpectedly |
//!
//! To register it, add one line next to the other routes in `server::configure`:
//!
//! ```ignore
//! crate::pdf::route("/v1/pdf_to_markdown", config);
//! ```
//!
//! [`route`] also raises actix's default payload limit (256 KiB) to match
//! [`crate::pdf::Options::max_bytes`], so a real upload does not die at the
//! extractor before the size check in the core ever runs.

use actix_web::{HttpResponse, http::StatusCode, web};

use crate::pdf::{Extraction, Options, PdfError};

/// `POST <path>`: an uploaded PDF, converted to Markdown.
pub async fn convert(options: web::Data<Options>, body: web::Bytes) -> HttpResponse {
    convert_with(options.get_ref().clone(), body).await
}

/// Run the conversion on the blocking thread pool: parsing a PDF is CPU-bound
/// and must not sit on an actix worker.
///
/// # Errors
/// Actix worker failure (the blocking pool is gone) surfaces as a 500.
pub async fn convert_with(options: Options, body: web::Bytes) -> HttpResponse {
    // Check before spawning: nothing but a wasted thread otherwise.
    if body.len() > options.max_bytes {
        return respond(Err(PdfError::TooLarge {
            size: body.len(),
            max: options.max_bytes,
        }));
    }
    let result = web::block(move || crate::pdf::extract_markdown(&body, &options)).await;
    match result {
        Ok(inner) => respond(inner),
        Err(error) => {
            log::error!("pdf extraction task failed: {error}");
            HttpResponse::build(StatusCode::INTERNAL_SERVER_ERROR).json(ErrorResponse {
                error: "pdf extraction failed".to_owned(),
            })
        }
    }
}

/// The JSON shape of a successful conversion.
#[derive(Debug, serde::Serialize)]
pub struct ExtractionResponse {
    pub markdown: String,
    pub page_count: u32,
    pub title: Option<String>,
    pub incomplete: bool,
    pub warnings: Vec<String>,
}

impl From<Extraction> for ExtractionResponse {
    fn from(extraction: Extraction) -> Self {
        Self {
            markdown: extraction.markdown,
            page_count: extraction.page_count,
            title: extraction.title,
            incomplete: extraction.incomplete,
            warnings: extraction.warnings,
        }
    }
}

#[derive(Debug, serde::Serialize)]
struct ErrorResponse {
    error: String,
}

fn respond(result: Result<Extraction, PdfError>) -> HttpResponse {
    match result {
        Ok(extraction) => HttpResponse::Ok().json(ExtractionResponse::from(extraction)),
        Err(error) => {
            log::warn!("pdf rejected: {error}");
            let status = StatusCode::from_u16(error.status())
                .expect("PdfError::status is always a valid HTTP status");
            HttpResponse::build(status).json(ErrorResponse {
                error: error.to_string(),
            })
        }
    }
}

/// Register the conversion endpoint at `path` with default options.
pub fn route(path: &'static str, config: &mut web::ServiceConfig) {
    route_with(path, &Options::default(), config);
}

/// Register the conversion endpoint at `path` with specific options; the
/// payload limit is raised to match `options.max_bytes`.
pub fn route_with(path: &'static str, options: &Options, config: &mut web::ServiceConfig) {
    config
        .app_data(web::Data::new(options.clone()))
        .app_data(web::PayloadConfig::new(options.max_bytes))
        .route(path, web::post().to(convert));
}

#[cfg(test)]
mod tests {
    use super::*;
    use actix_web::{App, test};

    #[tokio::test]
    async fn endpoint_converts_an_uploaded_pdf() {
        let app = test::init_service(App::new().configure(|config| {
            route_with("/v1/pdf_to_markdown", &Options::default(), config);
        }))
        .await;
        let request = test::TestRequest::post()
            .uri("/v1/pdf_to_markdown")
            .insert_header(("Content-Type", "application/pdf"))
            .set_payload(crate::pdf::tests::tiny_pdf(&["Hello decision engine"]))
            .to_request();
        let response = test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value = test::read_body_json(response).await;
        assert_eq!(body["page_count"], 1);
        assert!(
            body["markdown"]
                .as_str()
                .is_some_and(|m| m.contains("Hello decision engine"))
        );
    }

    #[tokio::test]
    async fn endpoint_rejects_garbage_with_a_bad_request() {
        let app = test::init_service(App::new().configure(|config| {
            route_with("/v1/pdf_to_markdown", &Options::default(), config);
        }))
        .await;
        let request = test::TestRequest::post()
            .uri("/v1/pdf_to_markdown")
            .set_payload(b"not a pdf".to_vec())
            .to_request();
        let response = test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: serde_json::Value = test::read_body_json(response).await;
        assert!(body["error"].as_str().is_some());
    }

    #[tokio::test]
    async fn endpoint_rejects_an_oversized_upload_with_413() {
        let options = Options {
            max_bytes: 64,
            ..Options::default()
        };
        let app = test::init_service(
            App::new().configure(|config| route_with("/v1/pdf_to_markdown", &options, config)),
        )
        .await;
        let request = test::TestRequest::post()
            .uri("/v1/pdf_to_markdown")
            .set_payload(crate::pdf::tests::tiny_pdf(&["Hello decision engine"]))
            .to_request();
        let response = test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
