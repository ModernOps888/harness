use harness_core::{HarnessError, Result};
use std::collections::HashMap;

pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

pub struct SafeTensorsReader;

impl SafeTensorsReader {
    pub fn parse_header(bytes: &[u8]) -> Result<HashMap<String, serde_json::Value>> {
        if bytes.len() < 8 {
            return Err(HarnessError::ModelLoad("Invalid SafeTensors header length".into()));
        }
        let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            HarnessError::ModelLoad("SafeTensors header length overflows usize".into())
        })?;
        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(HarnessError::ModelLoad(format!(
                "SafeTensors header length {} exceeds limit {}",
                header_len, MAX_SAFETENSORS_HEADER_BYTES
            )));
        }
        let end = 8usize.checked_add(header_len).ok_or_else(|| {
            HarnessError::ModelLoad("SafeTensors header end offset overflow".into())
        })?;
        if bytes.len() < end {
            return Err(HarnessError::ModelLoad("Truncated SafeTensors file".into()));
        }
        let header_json: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..end])?;
        Ok(header_json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflow_and_oversized_header_len() {
        let mut bad = Vec::new();
        bad.extend_from_slice(&u64::MAX.to_le_bytes());
        bad.extend_from_slice(b"{}");
        assert!(SafeTensorsReader::parse_header(&bad).is_err());

        let mut huge = Vec::new();
        huge.extend_from_slice(&((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1).to_le_bytes());
        huge.extend_from_slice(b"{}");
        assert!(SafeTensorsReader::parse_header(&huge).is_err());
    }
}
