// SPDX-License-Identifier: MIT
//! Custom `serde` helpers for fixed-size byte arrays larger than 32 bytes (IMEM/DMEM/TMEM)
//! supporting both binary formats (`postcard`) and sequence formats (`serde_json`) in `no_std`.

#[cfg(feature = "serde")]
pub mod byte_array_4096 {
    use core::fmt;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(bytes: &[u8; 4096], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[u8; 4096], D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Bytes4096Visitor;

        impl<'de> Visitor<'de> for Bytes4096Visitor {
            type Value = [u8; 4096];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 4096-byte buffer")
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v.len() != 4096 {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = [0u8; 4096];
                out.copy_from_slice(v);
                Ok(out)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = [0u8; 4096];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_bytes(Bytes4096Visitor)
    }
}
