//! PDF in, Markdown out.
//!
//! This module owns everything about turning an uploaded PDF into Markdown;
//! the HTTP surface lives in the `http` submodule, the decision model is not
//! involved. It is deliberately free of web-framework types: the core is one
//! function over bytes, so it is unit-testable and the server can call it from
//! a blocking thread without borrowing anything actix-specific.
//!
//! ```no_run
//! use local_decisions::pdf::{self, Options};
//!
//! let bytes: &[u8] = &std::fs::read("document.pdf")?;
//! let extraction = pdf::extract_markdown(bytes, &Options::default())?;
//! println!("{}", extraction.markdown);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The parse is backed by [`unpdf`](https://docs.rs/unpdf), a self-contained
//! Rust PDF parser — no external C libraries, no Python. Parsing is lenient by
//! default (a damaged document yields the pages that could be read); whatever
//! went missing along the way is reported in [`Extraction::incomplete`] and
//! [`Extraction::warnings`] rather than swallowed, so a page that silently
//! never arrived cannot be mistaken for a page that never existed.

mod http;

pub use http::route;

use unpdf::render::{PageMarkerStyle, RenderOptions};

/// Ceiling on an accepted upload, in bytes, unless the caller overrides
/// [`Options::max_bytes`]. Large enough for a real report, small enough that a
/// hostile upload cannot pin the CPU for a minute.
pub const DEFAULT_MAX_PDF_BYTES: usize = 20 * 1024 * 1024;

/// How aggressively the extracted Markdown is cleaned up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CleanupLevel {
    /// Keep the text as the parser produced it.
    None,
    /// Unicode normalisation only.
    Minimal,
    /// The unpdf default: collapse hyphenation and whitespace artefacts.
    #[default]
    Standard,
    /// For LLM consumption: also drop headers, footers and page furniture.
    Aggressive,
}

/// Knobs for [`extract_markdown`]. Every field has a sensible default, so
/// `Options::default()` is what an endpoint should ship with.
#[derive(Debug, Clone)]
pub struct Options {
    /// Reject uploads larger than this before touching the parser.
    pub max_bytes: usize,
    /// Text cleanup applied to the extracted Markdown.
    pub cleanup: CleanupLevel,
    /// Insert `<!-- page N -->` markers at page boundaries.
    pub page_markers: bool,
    /// Prepend YAML frontmatter built from the document metadata.
    pub frontmatter: bool,
    /// Run the lossless Markdown shape-refinement pass.
    pub refine: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_PDF_BYTES,
            cleanup: CleanupLevel::default(),
            page_markers: false,
            frontmatter: false,
            refine: false,
        }
    }
}

/// A successful conversion.
#[derive(Debug)]
pub struct Extraction {
    /// The document as Markdown, ready to hand to the decision API as `text`.
    pub markdown: String,
    /// Pages the document declares (1-indexed page numbers in the output).
    pub page_count: u32,
    /// Document title from the PDF metadata, when present.
    pub title: Option<String>,
    /// `true` when pages are known to be missing from the output.
    pub incomplete: bool,
    /// Everything a caller should know before trusting the text: unreadable
    /// content streams, suppressed text runs, damaged page sets.
    pub warnings: Vec<String>,
}

/// Why [`extract_markdown`] refused a document.
///
/// [`status`] gives the HTTP status the error maps to, so the server layer
/// stays a thin `match`.
#[derive(Debug)]
pub enum PdfError {
    /// The upload exceeded [`Options::max_bytes`].
    TooLarge { size: usize, max: usize },
    /// The bytes do not start with the PDF magic number.
    NotPdf,
    /// The document is encrypted; encrypted PDFs are not accepted.
    Encrypted,
    /// The document is damaged beyond what lenient parsing can recover.
    Corrupted(String),
    /// The document parsed but produced no text — a pure scan, or every page
    /// blank. `scanned` distinguishes an image-only scan (OCR is not
    /// supported) from a document with no content at all.
    NoText { scanned: bool },
    /// Extraction failed in a way that is not the caller's fault.
    Internal(String),
}

impl PdfError {
    /// HTTP status the server should answer with.
    #[must_use]
    pub fn status(&self) -> u16 {
        match self {
            Self::TooLarge { .. } => 413,
            Self::NotPdf | Self::Encrypted | Self::Corrupted(_) => 400,
            Self::NoText { .. } => 422,
            Self::Internal(_) => 500,
        }
    }
}

impl std::fmt::Display for PdfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { size, max } => {
                write!(f, "the upload is {size} bytes; the limit is {max}")
            }
            Self::NotPdf => f.write_str("the upload is not a PDF"),
            Self::Encrypted => f.write_str("the PDF is encrypted, which is not supported"),
            Self::Corrupted(detail) => write!(f, "the PDF is damaged: {detail}"),
            Self::NoText { scanned: true } => {
                f.write_str("the PDF has no text layer (it is a scan); OCR is not supported")
            }
            Self::NoText { scanned: false } => f.write_str("the PDF contains no extractable text"),
            Self::Internal(detail) => write!(f, "PDF extraction failed: {detail}"),
        }
    }
}

impl std::error::Error for PdfError {}

/// Convert PDF bytes to Markdown.
///
/// # Errors
/// Returns a [`PdfError`] when the upload is not an acceptable PDF; see the
/// variant list for the reasons and [`PdfError::status`] for how they map to
/// HTTP. Parsing is CPU-bound: call this off the request thread (the actix
/// wrapper in [`http`] already does, via `web::block`).
pub fn extract_markdown(bytes: &[u8], options: &Options) -> Result<Extraction, PdfError> {
    if bytes.len() > options.max_bytes {
        return Err(PdfError::TooLarge {
            size: bytes.len(),
            max: options.max_bytes,
        });
    }
    // A clean rejection for garbage before the parser gets a say.
    if unpdf::detect_format_from_bytes(bytes).is_err() {
        return Err(PdfError::NotPdf);
    }

    let doc = unpdf::parse_bytes(bytes).map_err(|error| map_parse_error(&error))?;
    if doc.page_count() == 0 {
        return Err(PdfError::Corrupted(
            "the document contains no readable pages".to_owned(),
        ));
    }

    let mut render = RenderOptions::new()
        .with_frontmatter(options.frontmatter)
        .with_page_markers(if options.page_markers {
            PageMarkerStyle::Comment
        } else {
            PageMarkerStyle::None
        });
    render.cleanup = match options.cleanup {
        CleanupLevel::None => None,
        CleanupLevel::Minimal => Some(unpdf::render::CleanupOptions::from_preset(
            unpdf::render::CleanupPreset::Minimal,
        )),
        CleanupLevel::Standard => Some(unpdf::render::CleanupOptions::standard()),
        CleanupLevel::Aggressive => Some(unpdf::render::CleanupOptions::from_preset(
            unpdf::render::CleanupPreset::Aggressive,
        )),
    };
    if options.refine {
        render = render.with_refine();
    }

    let markdown =
        unpdf::render::to_markdown(&doc, &render).map_err(|e| PdfError::Internal(e.to_string()))?;
    if markdown.trim().is_empty() {
        return Err(PdfError::NoText {
            scanned: doc.extraction_quality.is_scan_pdf,
        });
    }

    let quality = &doc.extraction_quality;
    let incomplete = quality.pages_incomplete;
    let mut warnings = Vec::new();
    if incomplete {
        warnings.push(match quality.declared_page_count {
            Some(declared) => format!(
                "extraction is incomplete: {declared} pages declared, {} extracted",
                doc.page_count()
            ),
            None => "extraction is incomplete: the declared page count was unreadable".to_owned(),
        });
    }
    if quality.suppressed_text_runs > 0 {
        warnings.push(format!(
            "{} text run(s) could not be decoded and are missing from the output",
            quality.suppressed_text_runs
        ));
    }
    if quality.undecodable_content_streams > 0 {
        warnings.push(format!(
            "{} content stream(s) could not be decoded and are missing from the output",
            quality.undecodable_content_streams
        ));
    }
    if let Some(warning) = quality.warning_message() {
        warnings.push(warning);
    }

    Ok(Extraction {
        markdown,
        page_count: doc.page_count(),
        title: doc.metadata.title.clone(),
        incomplete,
        warnings,
    })
}

/// Sort an `unpdf` error into the caller-facing variants.
fn map_parse_error(error: &unpdf::Error) -> PdfError {
    match error.kind() {
        unpdf::ErrorKind::Encrypted | unpdf::ErrorKind::InvalidPassword => PdfError::Encrypted,
        unpdf::ErrorKind::UnknownFormat => PdfError::NotPdf,
        unpdf::ErrorKind::Corrupted
        | unpdf::ErrorKind::PdfParse
        | unpdf::ErrorKind::UnsupportedVersion
        | unpdf::ErrorKind::MissingObject
        | unpdf::ErrorKind::PageOutOfRange
        | unpdf::ErrorKind::InvalidPageRange => PdfError::Corrupted(error.to_string()),
        _ => PdfError::Internal(error.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a valid single- or multi-page PDF with computed xref offsets.
    /// Each entry becomes one page with one line of Helvetica text.
    pub(crate) fn tiny_pdf(pages: &[&str]) -> Vec<u8> {
        let page_count = pages.len();
        let font_num = 3 + 2 * page_count;
        let mut objects: Vec<Vec<u8>> = Vec::new();
        objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
        let kids = (0..page_count)
            .map(|i| format!("{} 0 R", 3 + 2 * i))
            .collect::<Vec<_>>()
            .join(" ");
        objects.push(format!("<< /Type /Pages /Kids [{kids}] /Count {page_count} >>").into_bytes());
        for (i, text) in pages.iter().enumerate() {
            objects.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                     /Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {} 0 R >>",
                    4 + 2 * i
                )
                .into_bytes(),
            );
            let stream = format!("BT /F1 24 Tf 72 720 Td ({text}) Tj ET");
            objects.push(
                format!(
                    "<< /Length {} >>\nstream\n{stream}\nendstream",
                    stream.len()
                )
                .into_bytes(),
            );
        }
        objects.push(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        );

        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (index, object) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
            out.extend_from_slice(object);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for offset in offsets {
            out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    fn extract(bytes: &[u8]) -> Result<Extraction, PdfError> {
        extract_markdown(bytes, &Options::default())
    }

    #[test]
    fn extracts_text_from_a_tiny_pdf() {
        let extraction = extract(&tiny_pdf(&["Hello decision engine"])).expect("extracts");
        assert_eq!(extraction.page_count, 1);
        assert!(extraction.markdown.contains("Hello decision engine"));
        assert!(!extraction.incomplete);
        assert!(extraction.warnings.is_empty());
    }

    #[test]
    fn page_markers_and_counts_survive_multiple_pages() {
        let options = Options {
            page_markers: true,
            ..Options::default()
        };
        let extraction = extract_markdown(&tiny_pdf(&["first page", "second page"]), &options)
            .expect("extracts");
        assert_eq!(extraction.page_count, 2);
        assert!(extraction.markdown.contains("<!-- page 1 -->"));
        assert!(extraction.markdown.contains("<!-- page 2 -->"));
        assert!(extraction.markdown.contains("second page"));
    }

    #[test]
    fn rejects_non_pdf_bytes() {
        let error = extract(b"this is not a pdf at all").expect_err("rejected");
        assert!(matches!(error, PdfError::NotPdf));
        assert_eq!(error.status(), 400);
    }

    #[test]
    fn rejects_oversized_pdfs() {
        let options = Options {
            max_bytes: 16,
            ..Options::default()
        };
        let bytes = tiny_pdf(&["Hello decision engine"]);
        assert!(bytes.len() > 16);
        let error = extract_markdown(&bytes, &options).expect_err("rejected");
        assert!(matches!(error, PdfError::TooLarge { .. }));
        assert_eq!(error.status(), 413);
    }

    #[test]
    fn rejects_a_textless_document() {
        let bytes = tiny_pdf(&[""]);
        let error = extract(&bytes).expect_err("rejected");
        assert!(matches!(error, PdfError::NoText { scanned: false }));
        assert_eq!(error.status(), 422);
    }
}
