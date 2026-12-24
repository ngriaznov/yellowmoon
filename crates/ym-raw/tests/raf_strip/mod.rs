//! Takes the compressed strip and what the codec needs to know out of a RAF file
//! (`docs/39-fuji-raf.md` section 2), for the comparison and the timing of the decoder only. The
//! reader proper is `ym_raw::raf`.

use ym_raw::layout::{CfaColor, CfaPattern};
use ym_raw::raf::codec::{CodecMosaic, CodecParams};

/// The compressed strip of `file` and its parameters; `None` for an uncompressed RAF.
pub fn strip_of(file: &[u8]) -> Option<(&[u8], CodecParams)> {
    let big = |at: usize| Some(u32::from_be_bytes(*file.get(at..)?.first_chunk()?));
    let big16 = |at: usize| Some(u16::from_be_bytes(*file.get(at..)?.first_chunk()?));
    let lossless = match big(108)? {
        2 => true,
        3 => false,
        _ => return None,
    };

    // The tag block: the layout and the X-Trans table.
    let tags = big(92)? as usize;
    let mut at = tags + 4;
    let (mut layout, mut table) = (None, None);
    for _ in 0..big(tags)? {
        let (tag, len) = (big16(at)?, usize::from(big16(at + 2)?));
        let payload = file.get(at + 4..at + 4 + len)?;
        match tag {
            0x0130 => layout = Some(payload),
            0x0131 => table = Some(payload),
            _ => {}
        }
        at += 4 + len;
    }
    let mosaic = match (layout?, table) {
        // Stored in reverse order.
        (_, Some(stored)) => {
            let colors: Vec<CfaColor> = stored
                .iter()
                .rev()
                .map(|&c| CfaColor::from_tiff_code(c))
                .collect::<Option<_>>()?;
            CodecMosaic::XTrans(colors.try_into().ok()?)
        }
        ([10, 11, 9, 8], None) => CodecMosaic::Bayer(CfaPattern::RGGB),
        ([8, 9, 11, 10], None) => CodecMosaic::Bayer(CfaPattern::BGGR),
        _ => return None,
    };

    // The CFA block: a little-endian TIFF whose tag 0xF000 points to the private directory.
    let cfa = file.get(big(100)? as usize..)?;
    let le16 = |at: usize| Some(u16::from_le_bytes(*cfa.get(at..)?.first_chunk()?));
    let le32 = |at: usize| Some(u32::from_le_bytes(*cfa.get(at..)?.first_chunk()?));
    let value = |directory: usize, wanted: u16| {
        (0..usize::from(le16(directory)?))
            .map(|i| directory + 2 + 12 * i)
            .find(|&entry| le16(entry) == Some(wanted))
            .and_then(|entry| le32(entry + 8))
    };
    let private = value(le32(4)? as usize, 0xF000)? as usize;
    let field = |tag| value(private, tag).map(|v| v as usize);

    let params = CodecParams {
        width: field(0xF001)?,
        height: field(0xF002)?,
        bits: u16::try_from(field(0xF003)?).ok()?,
        lossless,
        mosaic,
    };
    let strip = cfa.get(field(0xF007)?..)?.get(..field(0xF008)?)?;
    Some((strip, params))
}
