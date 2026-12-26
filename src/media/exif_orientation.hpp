#pragma once

#include <cstdint>
#include <rfdetr/media.hpp>
#include <span>

namespace rfdetr::media {

/// EXIF orientation (1-8) recorded by a JPEG APP1 or PNG eXIf block.
///
/// Returns 1 when the block is absent, malformed, or stores a value outside 1-8, so a caller can
/// always apply the result unconditionally. Only the orientation tag is read; the image itself is
/// never decoded.
[[nodiscard]] int read_exif_orientation(std::span<const std::uint8_t> bytes) noexcept;

/// Turn `image` upright for an EXIF orientation value.
///
/// Values below 2 or above 8 are a no-op, matching a file without the tag. Orientations 5-8 swap
/// the width and height.
void apply_orientation(Image &image, int orientation);

} // namespace rfdetr::media
