#include "media/exif_orientation.hpp"

#include <array>
#include <cstring>
#include <vector>

namespace rfdetr::media {
namespace {

/// The EXIF tag that records how the camera was held.
constexpr std::uint16_t kOrientationTag = 0x0112;

/// Bounds-checked view over the bytes of one encoded image. Every accessor is only called after a
/// `has()` check, so a truncated or hostile block cannot read past the buffer.
class ByteView {
  public:
    ByteView(const std::uint8_t *data, size_t size) noexcept : data_(data), size_(size) {}

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] const std::uint8_t *data() const noexcept { return data_; }

    [[nodiscard]] bool has(size_t offset, size_t count) const noexcept {
        return offset <= size_ && count <= size_ - offset;
    }

    [[nodiscard]] std::uint8_t u8(size_t offset) const noexcept { return data_[offset]; }

    [[nodiscard]] std::uint16_t be16(size_t offset) const noexcept {
        return static_cast<std::uint16_t>((static_cast<std::uint16_t>(data_[offset]) << 8U) | data_[offset + 1]);
    }

    [[nodiscard]] std::uint32_t be32(size_t offset) const noexcept {
        return (static_cast<std::uint32_t>(data_[offset]) << 24U) |
               (static_cast<std::uint32_t>(data_[offset + 1]) << 16U) |
               (static_cast<std::uint32_t>(data_[offset + 2]) << 8U) | static_cast<std::uint32_t>(data_[offset + 3]);
    }

    [[nodiscard]] ByteView sub(size_t offset, size_t count) const noexcept { return ByteView(data_ + offset, count); }

  private:
    const std::uint8_t *data_;
    size_t size_;
};

/// Read a TIFF word in the block's own byte order.
[[nodiscard]] std::uint16_t read_u16(ByteView view, size_t offset, bool little_endian) noexcept {
    if (little_endian) {
        return static_cast<std::uint16_t>(view.u8(offset) | (static_cast<std::uint16_t>(view.u8(offset + 1)) << 8U));
    }
    return view.be16(offset);
}

/// Read a TIFF double-word in the block's own byte order.
[[nodiscard]] std::uint32_t read_u32(ByteView view, size_t offset, bool little_endian) noexcept {
    if (little_endian) {
        return static_cast<std::uint32_t>(view.u8(offset)) | (static_cast<std::uint32_t>(view.u8(offset + 1)) << 8U) |
               (static_cast<std::uint32_t>(view.u8(offset + 2)) << 16U) |
               (static_cast<std::uint32_t>(view.u8(offset + 3)) << 24U);
    }
    return view.be32(offset);
}

/// Scan IFD0 for the orientation tag. Returns 1 when the tag is absent or unreadable.
[[nodiscard]] int scan_ifd(ByteView tiff, size_t ifd_offset, bool little_endian) noexcept {
    if (!tiff.has(ifd_offset, 2)) {
        return 1;
    }

    const auto entry_count = read_u16(tiff, ifd_offset, little_endian);
    for (std::uint16_t index = 0; index < entry_count; ++index) {
        const size_t entry = ifd_offset + 2 + static_cast<size_t>(index) * 12;
        if (!tiff.has(entry, 12)) {
            return 1;
        }
        if (read_u16(tiff, entry, little_endian) != kOrientationTag) {
            continue;
        }
        const std::uint16_t type = read_u16(tiff, entry + 2, little_endian);
        if (read_u32(tiff, entry + 4, little_endian) != 1U) {
            return 1;
        }
        std::uint32_t value = 0;
        if (type == 3) { // SHORT
            value = read_u16(tiff, entry + 8, little_endian);
        } else if (type == 4) { // LONG
            value = read_u32(tiff, entry + 8, little_endian);
        } else {
            return 1;
        }
        return value >= 1U && value <= 8U ? static_cast<int>(value) : 1;
    }
    return 1;
}

/// Read IFD0's orientation tag from a TIFF block (the payload after `Exif\0\0` in JPEG, the whole
/// `eXIf` chunk in PNG). Both byte orders and SHORT/LONG values are accepted.
[[nodiscard]] int parse_tiff(ByteView tiff) noexcept {
    if (!tiff.has(0, 8)) {
        return 1;
    }
    bool little_endian = false;
    if (tiff.u8(0) == 'I' && tiff.u8(1) == 'I') {
        little_endian = true;
    } else if (tiff.u8(0) == 'M' && tiff.u8(1) == 'M') {
        little_endian = false;
    } else {
        return 1;
    }

    if (read_u16(tiff, 2, little_endian) != 42U) {
        return 1;
    }
    const std::uint32_t ifd_offset = read_u32(tiff, 4, little_endian);
    return scan_ifd(tiff, ifd_offset, little_endian);
}

/// Walk JPEG segments from SOI to SOS and parse the first APP1 `Exif` block.
[[nodiscard]] int parse_jpeg(ByteView jpeg) noexcept {
    size_t offset = 2; // past SOI
    while (offset + 1 < jpeg.size()) {
        if (jpeg.u8(offset) != 0xFF) {
            ++offset; // tolerate fill bytes between segments
            continue;
        }
        while (offset < jpeg.size() && jpeg.u8(offset) == 0xFF) {
            ++offset;
        }
        if (offset >= jpeg.size()) {
            break;
        }
        const std::uint8_t marker = jpeg.u8(offset++);
        // SOI, EOI, RSTn and TEM carry no length field.
        if (marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (!jpeg.has(offset, 2)) {
            break;
        }
        const std::uint16_t length = jpeg.be16(offset);
        if (length < 2 || !jpeg.has(offset, length)) {
            break;
        }
        if (marker == 0xE1) {
            const auto payload = jpeg.sub(offset + 2, length - 2);
            if (payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) {
                return parse_tiff(payload.sub(6, payload.size() - 6));
            }
        }
        if (marker == 0xDA) { // start of scan: no metadata follows
            break;
        }
        offset += length;
    }
    return 1;
}

/// Walk PNG chunks and parse an `eXIf` block, before or after the pixel data.
[[nodiscard]] int parse_png(ByteView png) noexcept {
    size_t offset = 8; // past the signature
    while (png.has(offset, 12)) {
        const std::uint32_t length = png.be32(offset);
        if (length > png.size() - offset - 12) {
            return 1; // corrupt chunk length
        }
        const auto type = png.sub(offset + 4, 4);
        if (std::memcmp(type.data(), "eXIf", 4) == 0) {
            return parse_tiff(png.sub(offset + 8, length));
        }
        if (std::memcmp(type.data(), "IEND", 4) == 0) {
            break;
        }
        offset += 12 + length;
    }
    return 1;
}

} // namespace

int read_exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
    if (bytes.size() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8) {
        return parse_jpeg(ByteView(bytes.data(), bytes.size()));
    }
    static constexpr std::array<std::uint8_t, 8> kPngSignature = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (bytes.size() >= kPngSignature.size() &&
        std::memcmp(bytes.data(), kPngSignature.data(), kPngSignature.size()) == 0) {
        return parse_png(ByteView(bytes.data(), bytes.size()));
    }
    return 1;
}

void apply_orientation(Image &image, int orientation) {
    if (image.empty() || orientation <= 1 || orientation > 8) {
        return;
    }
    const int width = image.width;
    const int height = image.height;
    const bool swaps_axes = orientation >= 5;
    const int out_width = swaps_axes ? height : width;
    const int out_height = swaps_axes ? width : height;

    // Transposes that keep the axes can run in place, but one buffer is simpler and the copy is
    // bounded by the image size; every caller decodes a single still.
    std::vector<std::uint8_t> turned(static_cast<size_t>(out_width) * static_cast<size_t>(out_height) * 3);
    const auto *src = image.bgr.data();
    const auto source_offset = [&](int x, int y) noexcept {
        return (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3U;
    };

    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            int sx = x;
            int sy = y;
            switch (orientation) {
            case 2: // mirror horizontally
                sx = width - 1 - x;
                break;
            case 3: // rotate 180
                sx = width - 1 - x;
                sy = height - 1 - y;
                break;
            case 4: // mirror vertically
                sy = height - 1 - y;
                break;
            case 5: // transpose
                sx = y;
                sy = x;
                break;
            case 6: // rotate 90 clockwise
                sx = y;
                sy = height - 1 - x;
                break;
            case 7: // transverse
                sx = width - 1 - y;
                sy = height - 1 - x;
                break;
            case 8: // rotate 90 counter-clockwise
                sx = width - 1 - y;
                sy = x;
                break;
            default:
                break;
            }
            std::memcpy(turned.data() +
                            (static_cast<size_t>(y) * static_cast<size_t>(out_width) + static_cast<size_t>(x)) * 3U,
                        src + source_offset(sx, sy), 3);
        }
    }

    image.width = out_width;
    image.height = out_height;
    image.bgr = std::move(turned);
}

} // namespace rfdetr::media
