//! Contêiner: cabeçalho, índice e seções independentes. Cada seção se lê
//! sozinha, e é isso que permite carregar um LOD ou um nível de textura sem
//! tocar no resto do arquivo.

use bytemuck::{AnyBitPattern, NoUninit, Pod, Zeroable};
use cosmos_animation::{ClipError, SkeletonError};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
};

// Os números vão para o disco como estão na memória.
const _: () = assert!(cfg!(target_endian = "little"));

/// Muda a cada alteração de leiaute. Não há leitor de versão antiga: a origem
/// está guardada e o arquivo é refeito pelo conversor.
pub const VERSION: u32 = 3;
const MAGIC: [u8; 8] = *b"PZASSET\0";
const ALIGNMENT: usize = 16;
const MOST_SECTIONS: u32 = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Kind {
    Catalog = 1,
    Clip = 2,
    Geometry = 3,
    Mip = 4,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Header {
    magic: [u8; 8],
    version: u32,
    sections: u32,
    index_checksum: u64,
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Entry {
    kind: u32,
    index: u32,
    offset: u64,
    size: u64,
    checksum: u64,
}

#[derive(Debug)]
pub enum AssetError {
    Io(io::Error),
    NotAnAsset,
    /// Feito por outra versão do conversor.
    WrongVersion(u32),
    /// Os bytes não são os que o conversor gravou.
    Corrupted,
    /// O pedido não existe neste arquivo.
    Missing,
    /// Conteúdo íntegro, mas sem sentido: erro de quem gravou.
    Invalid(&'static str),
    Skeleton(SkeletonError),
    Clip(ClipError),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "leitura falhou: {e}"),
            Self::NotAnAsset => write!(f, "não é um arquivo de asset"),
            Self::WrongVersion(v) => {
                write!(f, "versão {v}, esperada {VERSION}: converta de novo")
            }
            Self::Corrupted => write!(f, "arquivo corrompido"),
            Self::Missing => write!(f, "o arquivo não contém o que foi pedido"),
            Self::Invalid(what) => write!(f, "{what}"),
            Self::Skeleton(e) => write!(f, "{e}"),
            Self::Clip(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for AssetError {}

impl From<io::Error> for AssetError {
    fn from(e: io::Error) -> Self {
        // Fim antes da hora é dano no arquivo, e não falha do disco.
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Self::Corrupted
        } else {
            Self::Io(e)
        }
    }
}
impl From<SkeletonError> for AssetError {
    fn from(e: SkeletonError) -> Self {
        Self::Skeleton(e)
    }
}
impl From<ClipError> for AssetError {
    fn from(e: ClipError) -> Self {
        Self::Clip(e)
    }
}

/// Soma de verificação de 64 bits em quatro trilhas. Cada passo é inversível,
/// então trocar qualquer palavra isolada sempre muda o resultado.
fn checksum(bytes: &[u8]) -> u64 {
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    let step = |state: u64, word: u64| (state ^ word).wrapping_mul(MIX).rotate_left(29);
    let mut lanes = [1_u64, 2, 3, 4];
    let mut feed = |chunk: &[u8; 32]| {
        for (lane, word) in lanes.iter_mut().zip(chunk.as_chunks().0) {
            *lane = step(*lane, u64::from_le_bytes(*word));
        }
    };
    let (chunks, rest) = bytes.as_chunks();
    chunks.iter().for_each(&mut feed);
    let mut tail = [0; 32];
    tail[..rest.len()].copy_from_slice(rest);
    feed(&tail);
    lanes.into_iter().fold(bytes.len() as u64, step)
}

/// Bytes de uma seção em construção.
#[derive(Default)]
pub(crate) struct Section(Vec<u8>);

impl Section {
    pub fn put<T: NoUninit>(&mut self, value: T) {
        self.0.extend_from_slice(bytemuck::bytes_of(&value));
    }
    pub fn list<T: NoUninit>(&mut self, values: &[T]) {
        self.put(values.len() as u32);
        self.0.extend_from_slice(bytemuck::cast_slice(values));
    }
    pub fn text(&mut self, text: &str) {
        self.list(text.as_bytes());
    }
}

#[derive(Default)]
pub(crate) struct Writer(Vec<(Kind, u32, Vec<u8>)>);

impl Writer {
    pub fn add(&mut self, kind: Kind, index: u32, section: Section) {
        self.0.push((kind, index, section.0));
    }

    pub fn finish(self) -> Vec<u8> {
        let mut entries = Vec::new();
        let mut at = size_of::<Header>() + self.0.len() * size_of::<Entry>();
        for (kind, index, bytes) in &self.0 {
            at = at.next_multiple_of(ALIGNMENT);
            entries.push(Entry {
                kind: *kind as u32,
                index: *index,
                offset: at as u64,
                size: bytes.len() as u64,
                checksum: checksum(bytes),
            });
            at += bytes.len();
        }
        let index: &[u8] = bytemuck::cast_slice(&entries);
        let header = Header {
            magic: MAGIC,
            version: VERSION,
            sections: entries.len() as u32,
            index_checksum: checksum(index),
        };
        let mut out = Vec::with_capacity(at);
        out.extend_from_slice(bytemuck::bytes_of(&header));
        out.extend_from_slice(index);
        for (_, _, bytes) in &self.0 {
            out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
            out.extend_from_slice(bytes);
        }
        out
    }
}

/// Leitor das seções de um arquivo aberto.
#[derive(Debug)]
pub(crate) struct Sections<R> {
    source: R,
    entries: Vec<Entry>,
}

impl<R: Read + Seek> Sections<R> {
    pub fn open(mut source: R) -> Result<Self, AssetError> {
        let length = source.seek(SeekFrom::End(0))?;
        source.rewind()?;
        let mut header = Header::zeroed();
        source.read_exact(bytemuck::bytes_of_mut(&mut header))?;
        if header.magic != MAGIC {
            return Err(AssetError::NotAnAsset);
        }
        if header.version != VERSION {
            return Err(AssetError::WrongVersion(header.version));
        }
        // Tamanhos vêm do arquivo: conferidos antes de reservar memória.
        let index = u64::from(header.sections) * size_of::<Entry>() as u64;
        let start = size_of::<Header>() as u64 + index;
        if header.sections > MOST_SECTIONS || start > length {
            return Err(AssetError::Corrupted);
        }
        let mut entries = vec![Entry::zeroed(); header.sections as usize];
        source.read_exact(bytemuck::cast_slice_mut(&mut entries))?;
        let inside = |e: &Entry| {
            e.offset >= start
                && e.offset
                    .checked_add(e.size)
                    .is_some_and(|end| end <= length)
        };
        if checksum(bytemuck::cast_slice(&entries)) != header.index_checksum
            || !entries.iter().all(inside)
        {
            return Err(AssetError::Corrupted);
        }
        Ok(Self { source, entries })
    }

    pub fn count(&self, kind: Kind) -> usize {
        self.entries
            .iter()
            .filter(|e| e.kind == kind as u32)
            .count()
    }

    pub fn read(&mut self, kind: Kind, index: u32) -> Result<Vec<u8>, AssetError> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.kind == kind as u32 && e.index == index)
            .ok_or(AssetError::Missing)?;
        let mut bytes = vec![0; entry.size as usize];
        self.source.seek(SeekFrom::Start(entry.offset))?;
        self.source.read_exact(&mut bytes)?;
        if checksum(&bytes) != entry.checksum {
            return Err(AssetError::Corrupted);
        }
        Ok(bytes)
    }
}

/// Consome uma seção já conferida. Pedir além do fim é erro, nunca pânico.
pub(crate) struct Cursor<'a>(pub &'a [u8]);

impl<'a> Cursor<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8], AssetError> {
        let (taken, rest) = self
            .0
            .split_at_checked(count)
            .ok_or(AssetError::Corrupted)?;
        self.0 = rest;
        Ok(taken)
    }
    pub fn take<T: AnyBitPattern>(&mut self) -> Result<T, AssetError> {
        Ok(bytemuck::pod_read_unaligned(self.bytes(size_of::<T>())?))
    }
    pub fn list<T: AnyBitPattern + NoUninit>(&mut self) -> Result<Vec<T>, AssetError> {
        let count = self.take::<u32>()? as usize;
        let size = count
            .checked_mul(size_of::<T>())
            .ok_or(AssetError::Corrupted)?;
        Ok(bytemuck::pod_collect_to_vec(self.bytes(size)?))
    }
    pub fn text(&mut self) -> Result<String, AssetError> {
        String::from_utf8(self.list()?).map_err(|_| AssetError::Corrupted)
    }
    /// Quantos itens vêm a seguir. Cada um ocupa ao menos um byte, o que
    /// impede uma contagem falsa de reservar memória sem fim.
    pub fn count(&mut self) -> Result<usize, AssetError> {
        let count = self.take::<u32>()? as usize;
        if count > self.0.len() {
            return Err(AssetError::Corrupted);
        }
        Ok(count)
    }
    pub fn end(self) -> Result<(), AssetError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(AssetError::Corrupted)
        }
    }
}

/// Refaz as somas de um arquivo adulterado, para o teste chegar às
/// conferências que vêm depois delas.
#[cfg(test)]
pub(crate) fn reseal(bytes: &mut [u8]) {
    let (head, entry) = (size_of::<Header>(), size_of::<Entry>());
    let mut header: Header = bytemuck::pod_read_unaligned(&bytes[..head]);
    let count = (header.sections as usize).min((bytes.len() - head) / entry);
    for i in 0..count {
        let at = head + i * entry;
        let mut own: Entry = bytemuck::pod_read_unaligned(&bytes[at..at + entry]);
        let start = (own.offset as usize).min(bytes.len());
        let end = start.saturating_add(own.size as usize).min(bytes.len());
        own.checksum = checksum(&bytes[start..end]);
        bytes[at..at + entry].copy_from_slice(bytemuck::bytes_of(&own));
    }
    header.index_checksum = checksum(&bytes[head..head + count * entry]);
    bytes[..head].copy_from_slice(bytemuck::bytes_of(&header));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_notices_every_bit_and_the_length() {
        let bytes: Vec<u8> = (0..101).map(|i| (i * 37) as u8).collect();
        let good = checksum(&bytes);
        for byte in 0..bytes.len() {
            for bit in 0..8 {
                let mut bad = bytes.clone();
                bad[byte] ^= 1 << bit;
                assert_ne!(checksum(&bad), good, "{byte}:{bit}");
            }
        }
        let mut padded = bytes.clone();
        padded.push(0);
        assert_ne!(checksum(&padded), good);
        assert_ne!(checksum(&bytes[..100]), good);
    }

    #[test]
    fn cursor_refuses_lengths_that_do_not_fit() {
        let mut section = Section::default();
        section.list(&[1_u32, 2, 3]);
        section.text("coração");
        let mut cursor = Cursor(&section.0);
        assert_eq!(cursor.list::<u32>().unwrap(), [1, 2, 3]);
        assert_eq!(cursor.text().unwrap(), "coração");
        cursor.end().unwrap();

        let mut huge = Section::default();
        huge.put(u32::MAX);
        assert!(Cursor(&huge.0).list::<u32>().is_err());
        assert!(Cursor(&huge.0).count().is_err());
        assert!(Cursor(&huge.0).text().is_err());
        assert!(Cursor(&huge.0[..3]).take::<u32>().is_err());
        assert!(Cursor(&huge.0).end().is_err());
    }
}
