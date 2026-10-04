//! Text handling that mirrors `gliner2`.
//!
//! The model never sees a raw string: `gliner2` splits the input into words
//! with a regular expression, lower-cases every word, and then encodes each word
//! on its own with the checkpoint's `SentencePiece` (Unigram) tokenizer. Both
//! halves are reproduced here so the token stream is byte-identical to the
//! Python implementation.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use regex::Regex;

/// `gliner2.processing.word_splitter.WhitespaceTokenSplitter`.
const SPLIT_PATTERN: &str = concat!(
    r"(?:https?://[^\s]+|www\.[^\s]+)",
    r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}",
    r"|@[a-z0-9_]+",
    r"|\w+(?:[-_]\w+)*",
    r"|\S",
);

/// Splits text into `(lowercased word, start, end)` triples.
pub struct WordSplitter {
    pattern: Regex,
}

impl WordSplitter {
    pub(crate) fn new() -> Result<Self, String> {
        let pattern = Regex::new(SPLIT_PATTERN)
            .map_err(|error| format!("cannot compile the word splitter: {error}"))?;
        Ok(Self { pattern })
    }

    /// A splitter that matches nothing, for tests that never split text.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            pattern: Regex::new(r"$^").expect("an empty pattern"),
        }
    }

    /// Split `text` into words, lower-casing each one and recording its offsets.
    ///
    /// Only the token text matters for classification; the offsets are kept so
    /// the splitter stays a drop-in for `gliner2`'s callable splitter.
    pub(crate) fn split(&self, text: &str) -> Vec<(String, usize, usize)> {
        self.pattern
            .find_iter(text)
            .map(|found| (found.as_str().to_lowercase(), found.start(), found.end()))
            .collect()
    }
}

/// The checkpoint tokenizer, loaded straight from `tokenizer.json`.
///
/// Words repeat heavily inside a schema and across requests, so encoded words
/// are memoized the same way `gliner2` memoizes `tokenizer.tokenize`.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Tokenizer {
    pub(crate) fn from_file(path: &Path) -> Result<Self, String> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|error| format!("cannot load {}: {error}", path.display()))?;
        Ok(Self {
            inner,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// A tokenizer that encodes nothing, for tests that never tokenize.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        let inner = tokenizers::Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .build()
                .expect("an empty model"),
        );
        Self {
            inner,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Encode a single word or schema token, without `[CLS]`/`[SEP]`.
    pub(crate) fn encode(&self, word: &str) -> Result<Vec<u32>, String> {
        if let Ok(cache) = self.cache.lock()
            && let Some(ids) = cache.get(word)
        {
            return Ok(ids.clone());
        }
        let ids = self
            .inner
            .encode(word, false)
            .map_err(|error| format!("cannot tokenize {word:?}: {error}"))?
            .get_ids()
            .to_vec();
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(word.to_owned(), ids.clone());
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{Tokenizer, WordSplitter};

    fn splitter() -> WordSplitter {
        WordSplitter::new().expect("splitter")
    }

    #[test]
    fn splits_words_keeps_punctuation_and_offsets() {
        let words = splitter().split("Hello, brave new world!");
        let text: Vec<&str> = words.iter().map(|(word, _, _)| word.as_str()).collect();
        assert_eq!(text, ["hello", ",", "brave", "new", "world", "!"]);
        assert_eq!(words[0].1, 0);
        assert_eq!(words[0].2, 5);
    }

    #[test]
    fn keeps_urls_and_emails_intact() {
        let words = splitter().split("mail ops@example.com or see https://example.com/a?b=1 now");
        let text: Vec<&str> = words.iter().map(|(word, _, _)| word.as_str()).collect();
        assert_eq!(
            text,
            [
                "mail",
                "ops@example.com",
                "or",
                "see",
                "https://example.com/a?b=1",
                "now"
            ]
        );
    }

    #[test]
    fn tokenizer_is_optional_without_a_file() {
        // Guards the constructor signature; a real load is covered by the
        // integration test that runs against the downloaded checkpoint.
        assert!(Tokenizer::from_file(Path::new("/nonexistent/tokenizer.json")).is_err());
    }
}
