// SPDX-License-Identifier: MIT
//! Custom `serde` helpers for large buffers and fixed-size arrays (> 32 elements)
//! supporting both compact binary (`postcard`) and JSON (`serde_json`) in `no_std` + `alloc`.

#[cfg(feature = "serde")]
pub mod byte_vec {
    use alloc::vec::Vec;
    use core::fmt;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ByteVecVisitor;

        impl<'de> Visitor<'de> for ByteVecVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a byte buffer")
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(v)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_bytes(ByteVecVisitor)
    }
}

#[cfg(feature = "serde")]
pub mod array_fixed {
    use alloc::vec::Vec;
    use core::fmt;
    use core::marker::PhantomData;
    use serde::de::{self, Deserialize, SeqAccess, Visitor};
    use serde::ser::{Serialize, SerializeTuple};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S, T, const N: usize>(arr: &[T; N], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        let mut tup = serializer.serialize_tuple(N)?;
        for item in arr.iter() {
            tup.serialize_element(item)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D, T, const N: usize>(deserializer: D) -> Result<[T; N], D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de>,
    {
        struct ArrayVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T, const N: usize> Visitor<'de> for ArrayVisitor<T, N>
        where
            T: Deserialize<'de>,
        {
            type Value = [T; N];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a fixed-size array of length {N}")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut vec = Vec::with_capacity(N);
                for i in 0..N {
                    let elem = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                    vec.push(elem);
                }
                vec.try_into()
                    .map_err(|_| de::Error::custom("failed to convert sequence into fixed array"))
            }
        }

        deserializer.deserialize_tuple(N, ArrayVisitor::<T, N>(PhantomData))
    }
}

#[cfg(feature = "serde")]
pub mod boxed_array_fixed {
    use alloc::boxed::Box;
    use alloc::vec::Vec;
    use core::fmt;
    use core::marker::PhantomData;
    use serde::de::{self, Deserialize, SeqAccess, Visitor};
    use serde::ser::Serialize;
    use serde::{Deserializer, Serializer};

    #[allow(clippy::borrowed_box)]
    pub fn serialize<S, T, const N: usize>(
        arr: &Box<[T; N]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        super::array_fixed::serialize::<S, T, N>(arr.as_ref(), serializer)
    }

    pub fn deserialize<'de, D, T, const N: usize>(deserializer: D) -> Result<Box<[T; N]>, D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de>,
    {
        struct BoxedArrayVisitor<T, const N: usize>(PhantomData<T>);

        impl<'de, T, const N: usize> Visitor<'de> for BoxedArrayVisitor<T, N>
        where
            T: Deserialize<'de>,
        {
            type Value = Box<[T; N]>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a boxed fixed-size array of length {N}")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut vec = Vec::with_capacity(N);
                for i in 0..N {
                    let elem = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                    vec.push(elem);
                }
                let boxed_slice: Box<[T]> = vec.into_boxed_slice();
                boxed_slice.try_into().map_err(|_| {
                    de::Error::custom("failed to convert boxed slice into fixed array")
                })
            }
        }

        deserializer.deserialize_tuple(N, BoxedArrayVisitor::<T, N>(PhantomData))
    }
}
