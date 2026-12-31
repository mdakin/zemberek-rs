use core::mem::size_of;
use crate::{cast_ref, cast_slice, PackError, Pod};

pub const HASH_MULTIPLIER: u32 = 16_777_619;
pub const INITIAL_HASH_SEED: u32 = 0x811C_9DC5;

pub const MPHF_I16_FORMAT_MULTI_LEVEL: u32 = 0;
pub const MPHF_I16_FORMAT_COMPACT: u32 = 1;

const COMPACT_P1: u64 = 0x9E37_79B9_7F4A_7C15;
const COMPACT_LEN_MIX: u64 = 0x517C_C1B7_2722_0A95;

#[inline]
const fn compact_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
const fn compact_mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

#[inline]
const fn fast_range(hash: u32, range: u32) -> usize {
    (((hash as u64) * (range as u64)) >> 32) as usize
}

/// Bit-exact port of `CompactMphf.hash64(p1, ...)` over UTF-8 `&str` segments without allocating.
#[inline]
pub fn compact_hash64_str_parts(parts: &[&str]) -> u64 {
    let mut h: u64 = 0;
    let mut u16_len: u64 = 0;
    let mut u16_buf = [0u16; 2];
    for &part in parts {
        if part.is_ascii() {
            for &b in part.as_bytes() {
                h = h.wrapping_mul(COMPACT_P1).wrapping_add(b as u64);
            }
            u16_len += part.len() as u64;
        } else {
            for ch in part.chars() {
                if (ch as u32) <= 0xFFFF {
                    h = h.wrapping_mul(COMPACT_P1).wrapping_add(ch as u64);
                    u16_len += 1;
                } else {
                    for &u in ch.encode_utf16(&mut u16_buf).iter() {
                        h = h.wrapping_mul(COMPACT_P1).wrapping_add(u as u64);
                        u16_len += 1;
                    }
                }
            }
        }
    }
    compact_mix64(h ^ u16_len.wrapping_mul(COMPACT_LEN_MIX))
}

/// Computes `(CompactMphf.hash64(parts), java String.hashCode() as u32)` in one zero-alloc pass.
#[inline]
pub fn compact_sig_and_java_hc(parts: &[&str]) -> (u64, u32) {
    let mut h: u64 = 0;
    let mut jh: i32 = 0;
    let mut u16_len: u64 = 0;
    let mut u16_buf = [0u16; 2];
    for &part in parts {
        if part.is_ascii() {
            for &b in part.as_bytes() {
                h = h.wrapping_mul(COMPACT_P1).wrapping_add(b as u64);
                jh = jh.wrapping_mul(31).wrapping_add(b as i32);
            }
            u16_len += part.len() as u64;
        } else {
            for ch in part.chars() {
                if (ch as u32) <= 0xFFFF {
                    h = h.wrapping_mul(COMPACT_P1).wrapping_add(ch as u64);
                    jh = jh.wrapping_mul(31).wrapping_add(ch as i32);
                    u16_len += 1;
                } else {
                    for &u in ch.encode_utf16(&mut u16_buf).iter() {
                        h = h.wrapping_mul(COMPACT_P1).wrapping_add(u as u64);
                        jh = jh.wrapping_mul(31).wrapping_add(u as i32);
                        u16_len += 1;
                    }
                }
            }
        }
    }
    (compact_mix64(h ^ u16_len.wrapping_mul(COMPACT_LEN_MIX)), jh as u32)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QwtSectionHeader {
    pub count: u32,
    pub level_count: u32,
    pub total_failed_u32: u32,
    pub total_seeds_bytes: u32,
}

const _: () = assert!(size_of::<QwtSectionHeader>() == 16);
unsafe impl Pod for QwtSectionHeader {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MphfLevelDesc {
    pub key_amount: u32,
    pub bucket_amount: u32,
    pub seeds_offset: u32,
    pub failed_offset: u32,
    pub failed_len: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<MphfLevelDesc>() == 24);
unsafe impl Pod for MphfLevelDesc {}

/// Bit-exact port of `MultiLevelMphf.hash(int d0, int d1, int seed)` in Java Zemberek.
#[inline]
pub fn mphf_hash_u64(feature_key: u64, seed: i32) -> u32 {
    let d0 = feature_key as u32;
    let d1 = (feature_key >> 32) as u32;
    let mut d: u32 = if seed > 0 {
        seed as u32
    } else {
        INITIAL_HASH_SEED
    };
    d = (d ^ d0).wrapping_mul(HASH_MULTIPLIER);
    d = (d ^ d1).wrapping_mul(HASH_MULTIPLIER);
    d & 0x7FFF_FFFF
}

/// Bit-exact port of `FeatureHash.fingerprint16(long featureKey)`.
#[inline]
pub fn fingerprint16(feature_key: u64) -> u16 {
    let fp = ((feature_key >> 48) ^ (feature_key >> 32) ^ (feature_key >> 16)) as u16;
    if fp == 0 { 1 } else { fp }
}

/// Folds a 27-bit Java `String.hashCode() & 0x07FF_FFFF` fingerprint into a non-zero `u16`.
#[inline]
pub const fn fp16_from_fp27(fp27: u32) -> u16 {
    let fp = (((fp27 >> 11) ^ fp27) & 0xFFFF) as u16;
    if fp == 0 { 1 } else { fp }
}

/// Bit-exact port of `MultiLevelMphf.hash(String..., seed)` over UTF-8 `&str` segments without allocating.
#[inline]
pub fn mphf_hash_str_parts(parts: &[&str], seed: i32) -> u32 {
    let mut d: u32 = if seed > 0 {
        seed as u32
    } else {
        INITIAL_HASH_SEED
    };
    let mut u16_buf = [0u16; 2];
    for &part in parts {
        if part.is_ascii() {
            for &b in part.as_bytes() {
                d = (d ^ (b as u32)).wrapping_mul(HASH_MULTIPLIER);
            }
        } else {
            for ch in part.chars() {
                if (ch as u32) <= 0xFFFF {
                    d = (d ^ (ch as u32)).wrapping_mul(HASH_MULTIPLIER);
                } else {
                    for &u in ch.encode_utf16(&mut u16_buf).iter() {
                        d = (d ^ (u as u32)).wrapping_mul(HASH_MULTIPLIER);
                    }
                }
            }
        }
    }
    d & 0x7FFF_FFFF
}

/// Computes `(MultiLevelMphf.hash(parts, -1), java_hashcode & 0x07FF_FFFF)` in one zero-alloc pass.
#[inline]
pub fn mphf_init_and_java_fp27(parts: &[&str]) -> (u32, u32) {
    let mut d: u32 = INITIAL_HASH_SEED;
    let mut jh: i32 = 0;
    let mut u16_buf = [0u16; 2];
    for &part in parts {
        if part.is_ascii() {
            for &b in part.as_bytes() {
                let u = b as u32;
                d = (d ^ u).wrapping_mul(HASH_MULTIPLIER);
                jh = jh.wrapping_mul(31).wrapping_add(u as i32);
            }
        } else {
            for ch in part.chars() {
                if (ch as u32) <= 0xFFFF {
                    let u = ch as u32;
                    d = (d ^ u).wrapping_mul(HASH_MULTIPLIER);
                    jh = jh.wrapping_mul(31).wrapping_add(u as i32);
                } else {
                    for &u16_unit in ch.encode_utf16(&mut u16_buf).iter() {
                        let u = u16_unit as u32;
                        d = (d ^ u).wrapping_mul(HASH_MULTIPLIER);
                        jh = jh.wrapping_mul(31).wrapping_add(u as i32);
                    }
                }
            }
        }
    }
    (d & 0x7FFF_FFFF, (jh as u32) & 0x07FF_FFFF)
}

/// Zero-copy `MultiLevelMphf` view mapped directly over aligned `.zmbk` slices.
#[derive(Clone, Copy, Debug)]
pub struct MultiLevelMphfView<'a> {
    levels: &'a [MphfLevelDesc],
    failed_pool: &'a [u32],
    seeds_pool: &'a [u8],
}

impl<'a> MultiLevelMphfView<'a> {
    #[inline]
    pub(crate) const fn new(
        levels: &'a [MphfLevelDesc],
        failed_pool: &'a [u32],
        seeds_pool: &'a [u8],
    ) -> Self {
        Self {
            levels,
            failed_pool,
            seeds_pool,
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.levels.first().map_or(0, |l| l.key_amount as usize)
    }

    #[inline]
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Evaluates the minimal perfect hash slot `0..size()` for `feature_key`, matching
    /// `MultiLevelMphf.get(int k0, int k1, int initialHash)` bit-for-bit.
    #[inline]
    pub fn get_u64(&self, feature_key: u64) -> u32 {
        let initial_hash = mphf_hash_u64(feature_key, -1);
        for (i, lvl) in self.levels.iter().enumerate() {
            let bucket_idx = (initial_hash % lvl.bucket_amount) as usize;
            let seed = self.seeds_pool[lvl.seeds_offset as usize + bucket_idx] as i32;
            if seed != 0 {
                let slot = (mphf_hash_u64(feature_key, seed) % lvl.key_amount) as usize;
                if i == 0 {
                    return slot as u32;
                } else {
                    let prev = &self.levels[i - 1];
                    return self.failed_pool[prev.failed_offset as usize + slot];
                }
            }
        }
        0
    }

    /// Evaluates the minimal perfect hash slot `0..size()` for concatenated UTF-8 string parts,
    /// matching `MultiLevelMphf.get(String...)` bit-for-bit with zero heap allocations.
    #[inline]
    pub fn get_str_parts_with_init(&self, parts: &[&str], initial_hash: u32) -> u32 {
        for (i, lvl) in self.levels.iter().enumerate() {
            let bucket_idx = (initial_hash % lvl.bucket_amount) as usize;
            let seed = self.seeds_pool[lvl.seeds_offset as usize + bucket_idx] as i32;
            if seed != 0 {
                let slot = (mphf_hash_str_parts(parts, seed) % lvl.key_amount) as usize;
                if i == 0 {
                    return slot as u32;
                } else {
                    let prev = &self.levels[i - 1];
                    return self.failed_pool[prev.failed_offset as usize + slot];
                }
            }
        }
        0
    }
}

/// Zero-copy view over a `QuantizedWeightTable` (`MultiLevelMphf` + 16-bit FP + `f32[256]` codebook).
#[derive(Clone, Copy, Debug)]
pub struct QuantizedWeightTableView<'a> {
    mphf: MultiLevelMphfView<'a>,
    codebook: &'a [f32; 256],
    fingerprints: &'a [u16],
    codes: &'a [u8],
}

impl<'a> QuantizedWeightTableView<'a> {
    pub fn from_section_bytes(bytes: &'a [u8]) -> Result<Self, PackError> {
        let hdr = cast_ref::<QwtSectionHeader>(bytes)?;
        let count = hdr.count as usize;
        let level_count = hdr.level_count as usize;
        let total_failed = hdr.total_failed_u32 as usize;
        let total_seeds = hdr.total_seeds_bytes as usize;

        let mut cursor = size_of::<QwtSectionHeader>();

        let cb_end = cursor.checked_add(256 * 4).ok_or(PackError::MalformedSection)?;
        let cb_slice = cast_slice::<f32>(&bytes[cursor..cb_end], 256)?;
        let codebook: &'a [f32; 256] = cb_slice.try_into().map_err(|_| PackError::MalformedSection)?;
        cursor = cb_end;

        let lvls_bytes = level_count
            .checked_mul(size_of::<MphfLevelDesc>())
            .ok_or(PackError::MalformedSection)?;
        let lvls_end = cursor.checked_add(lvls_bytes).ok_or(PackError::MalformedSection)?;
        let levels = cast_slice::<MphfLevelDesc>(&bytes[cursor..lvls_end], level_count)?;
        cursor = lvls_end;

        let failed_bytes = total_failed.checked_mul(4).ok_or(PackError::MalformedSection)?;
        let failed_end = cursor.checked_add(failed_bytes).ok_or(PackError::MalformedSection)?;
        let failed_pool = cast_slice::<u32>(&bytes[cursor..failed_end], total_failed)?;
        cursor = failed_end;

        let fp_bytes = count.checked_mul(2).ok_or(PackError::MalformedSection)?;
        let fp_end = cursor.checked_add(fp_bytes).ok_or(PackError::MalformedSection)?;
        let fingerprints = cast_slice::<u16>(&bytes[cursor..fp_end], count)?;
        cursor = fp_end;

        let codes_end = cursor.checked_add(count).ok_or(PackError::MalformedSection)?;
        if codes_end > bytes.len() {
            return Err(PackError::MalformedSection);
        }
        let codes = &bytes[cursor..codes_end];
        cursor = codes_end;

        let seeds_end = cursor.checked_add(total_seeds).ok_or(PackError::MalformedSection)?;
        if seeds_end > bytes.len() {
            return Err(PackError::MalformedSection);
        }
        let seeds_pool = &bytes[cursor..seeds_end];

        for (i, lvl) in levels.iter().enumerate() {
            if lvl.bucket_amount == 0 || lvl.key_amount == 0 {
                return Err(PackError::MalformedSection);
            }
            let s_end = (lvl.seeds_offset as usize)
                .checked_add(lvl.bucket_amount as usize)
                .ok_or(PackError::MalformedSection)?;
            if s_end > seeds_pool.len() {
                return Err(PackError::MalformedSection);
            }
            let f_end = (lvl.failed_offset as usize)
                .checked_add(lvl.failed_len as usize)
                .ok_or(PackError::MalformedSection)?;
            if f_end > failed_pool.len() {
                return Err(PackError::MalformedSection);
            }
            if i > 0 && levels[i - 1].failed_len < lvl.key_amount {
                return Err(PackError::MalformedSection);
            }
        }
        if count > 0 && levels.first().map_or(0, |l| l.key_amount as usize) != count {
            return Err(PackError::MalformedSection);
        }

        Ok(Self {
            mphf: MultiLevelMphfView {
                levels,
                failed_pool,
                seeds_pool,
            },
            codebook,
            fingerprints,
            codes,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    #[inline]
    pub fn mphf(&self) -> &MultiLevelMphfView<'a> {
        &self.mphf
    }

    #[inline]
    pub fn get(&self, feature_key: u64) -> f32 {
        if self.codes.is_empty() {
            return 0.0;
        }
        let idx = self.mphf.get_u64(feature_key) as usize;
        if self.fingerprints[idx] == fingerprint16(feature_key) {
            self.codebook[self.codes[idx] as usize]
        } else {
            0.0
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MphfI16Header {
    pub count: u32,
    pub level_count: u32,
    pub total_failed_u32: u32,
    pub total_seeds_bytes: u32,
    pub scale: f32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<MphfI16Header>() == 24);
unsafe impl Pod for MphfI16Header {}

/// Zero-copy `CompactMphf` view mapped directly over aligned `.zmbk` slices.
///
/// Uses `MphfLevelDesc`: `failed_offset`/`failed_len` store each spilled level's `remap` slice
/// (empty on level 0), and `_pad` stores `level_salt`.
#[derive(Clone, Copy, Debug)]
pub struct CompactMphfView<'a> {
    levels: &'a [MphfLevelDesc],
    remap_pool: &'a [u32],
    seeds_pool: &'a [u8],
}

impl<'a> CompactMphfView<'a> {
    #[inline]
    pub fn size(&self) -> usize {
        self.levels.first().map_or(0, |l| l.key_amount as usize)
    }

    #[inline]
    pub fn get_from_signature(&self, signature: u64) -> u32 {
        if self.levels.is_empty() {
            return 0;
        }
        let h0 = signature as u32;
        let h1 = ((signature >> 32) as u32) | 1;

        let l0 = &self.levels[0];
        let b0 = fast_range(h0, l0.bucket_amount);
        let s0 = self.seeds_pool[l0.seeds_offset as usize + b0] as u32;
        if s0 != 0 {
            return fast_range(compact_mix32(h0.wrapping_add(s0.wrapping_mul(h1))), l0.key_amount)
                as u32;
        }

        for li in &self.levels[1..] {
            let salt = li._pad;
            let bi = fast_range(compact_mix32(h0 ^ salt), li.bucket_amount);
            let s = self.seeds_pool[li.seeds_offset as usize + bi] as u32;
            if s != 0 {
                let slot = fast_range(
                    compact_mix32(
                        h0.wrapping_add(s.wrapping_mul(h1))
                            .wrapping_add(salt),
                    ),
                    li.key_amount,
                );
                return self.remap_pool[li.failed_offset as usize + slot];
            }
        }
        0
    }

    #[inline]
    pub fn get_str_parts(&self, parts: &[&str]) -> u32 {
        self.get_from_signature(compact_hash64_str_parts(parts))
    }
}

/// Zero-copy view over a `MultiLevelMphf` (format 0, 27-bit FP) or `CompactMphf` (format 1, 32-bit FP)
/// + `i16` fixed-point weight table.
#[derive(Clone, Copy, Debug)]
pub struct MphfI16WeightTableView<'a> {
    mphf: MultiLevelMphfView<'a>,
    compact_mphf: CompactMphfView<'a>,
    is_compact: bool,
    scale: f32,
    fingerprints: &'a [u32],
    qweights: &'a [i16],
}

impl<'a> MphfI16WeightTableView<'a> {
    pub fn from_section_bytes(bytes: &'a [u8]) -> Result<Self, PackError> {
        let hdr = cast_ref::<MphfI16Header>(bytes)?;
        let is_compact = match hdr.reserved {
            MPHF_I16_FORMAT_MULTI_LEVEL => false,
            MPHF_I16_FORMAT_COMPACT => true,
            _ => return Err(PackError::MalformedSection),
        };
        let count = hdr.count as usize;
        let level_count = hdr.level_count as usize;
        let total_failed = hdr.total_failed_u32 as usize;
        let total_seeds = hdr.total_seeds_bytes as usize;
        let mut cursor = size_of::<MphfI16Header>();

        let lvls_end = cursor
            .checked_add(level_count.checked_mul(24).ok_or(PackError::MalformedSection)?)
            .ok_or(PackError::MalformedSection)?;
        let levels = cast_slice::<MphfLevelDesc>(&bytes[cursor..lvls_end], level_count)?;
        cursor = lvls_end;

        let failed_end = cursor
            .checked_add(total_failed.checked_mul(4).ok_or(PackError::MalformedSection)?)
            .ok_or(PackError::MalformedSection)?;
        let failed_pool = cast_slice::<u32>(&bytes[cursor..failed_end], total_failed)?;
        cursor = failed_end;

        let fp_end = cursor
            .checked_add(count.checked_mul(4).ok_or(PackError::MalformedSection)?)
            .ok_or(PackError::MalformedSection)?;
        let fingerprints = cast_slice::<u32>(&bytes[cursor..fp_end], count)?;
        cursor = fp_end;

        let qw_end = cursor
            .checked_add(count.checked_mul(2).ok_or(PackError::MalformedSection)?)
            .ok_or(PackError::MalformedSection)?;
        let qweights = cast_slice::<i16>(&bytes[cursor..qw_end], count)?;
        cursor = qw_end;

        let seeds_end = cursor
            .checked_add(total_seeds)
            .ok_or(PackError::MalformedSection)?;
        if seeds_end > bytes.len() {
            return Err(PackError::MalformedSection);
        }
        let seeds_pool = &bytes[cursor..seeds_end];

        for (i, lvl) in levels.iter().enumerate() {
            if lvl.bucket_amount == 0 || lvl.key_amount == 0 {
                return Err(PackError::MalformedSection);
            }
            let s_end = (lvl.seeds_offset as usize)
                .checked_add(lvl.bucket_amount as usize)
                .ok_or(PackError::MalformedSection)?;
            if s_end > seeds_pool.len() {
                return Err(PackError::MalformedSection);
            }
            let f_end = (lvl.failed_offset as usize)
                .checked_add(lvl.failed_len as usize)
                .ok_or(PackError::MalformedSection)?;
            if f_end > failed_pool.len() {
                return Err(PackError::MalformedSection);
            }
            if is_compact {
                if i > 0 && lvl.failed_len < lvl.key_amount {
                    return Err(PackError::MalformedSection);
                }
            } else if i > 0 && levels[i - 1].failed_len < lvl.key_amount {
                return Err(PackError::MalformedSection);
            }
        }
        if count > 0 && levels.first().map_or(0, |l| l.key_amount as usize) != count {
            return Err(PackError::MalformedSection);
        }
        if is_compact {
            for &remapped in failed_pool {
                if (remapped as usize) >= count {
                    return Err(PackError::MalformedSection);
                }
            }
        }

        Ok(Self {
            mphf: MultiLevelMphfView {
                levels,
                failed_pool,
                seeds_pool,
            },
            compact_mphf: CompactMphfView {
                levels,
                remap_pool: failed_pool,
                seeds_pool,
            },
            is_compact,
            scale: hdr.scale,
            fingerprints,
            qweights,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.qweights.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.qweights.is_empty()
    }

    #[inline]
    pub fn is_compact(&self) -> bool {
        self.is_compact
    }

    #[inline]
    pub fn fingerprints(&self) -> &'a [u32] {
        self.fingerprints
    }

    #[inline]
    pub fn get_with_fp32(&self, parts: &[&str], fp32: u32) -> f32 {
        if self.qweights.is_empty() {
            return 0.0;
        }
        if self.is_compact {
            let idx = self.compact_mphf.get_str_parts(parts) as usize;
            if self.fingerprints[idx] == fp32 {
                (self.qweights[idx] as f32) * self.scale
            } else {
                0.0
            }
        } else {
            self.get_with_fp27(parts, fp32 & 0x07FF_FFFF)
        }
    }

    #[inline]
    pub fn get_with_fp27(&self, parts: &[&str], fp27: u32) -> f32 {
        if self.qweights.is_empty() {
            return 0.0;
        }
        let init_hash = mphf_hash_str_parts(parts, -1);
        let idx = self.mphf.get_str_parts_with_init(parts, init_hash) as usize;
        if self.fingerprints[idx] == fp27 {
            (self.qweights[idx] as f32) * self.scale
        } else {
            0.0
        }
    }

    #[inline]
    pub fn get_str_parts(&self, parts: &[&str]) -> f32 {
        if self.qweights.is_empty() {
            return 0.0;
        }
        if self.is_compact {
            let (sig, fp32) = compact_sig_and_java_hc(parts);
            let idx = self.compact_mphf.get_from_signature(sig) as usize;
            if self.fingerprints[idx] == fp32 {
                (self.qweights[idx] as f32) * self.scale
            } else {
                0.0
            }
        } else {
            let (init_hash, fp27) = mphf_init_and_java_fp27(parts);
            let idx = self.mphf.get_str_parts_with_init(parts, init_hash) as usize;
            if self.fingerprints[idx] == fp27 {
                (self.qweights[idx] as f32) * self.scale
            } else {
                0.0
            }
        }
    }
}
