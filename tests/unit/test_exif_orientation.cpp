// EXIF orientation parsing and the stb decode path.
//
// The tag is metadata, so the only way to test it is to build the containers by hand: a JPEG with
// an APP1 Exif segment (both TIFF byte orders) and a PNG with an eXIf chunk. The end-to-end case
// writes a real JPEG through save_image() and inserts the segment afterwards, so no binary fixture
// is checked in and the test exercises the same decoder the application uses.

#include "media/exif_orientation.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <rfdetr/media.hpp>
#include <string>
#include <vector>

namespace {

using rfdetr::media::Image;

void write_bytes(const std::filesystem::path &path, const std::vector<std::uint8_t> &bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(file) << path;
    file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const auto size = static_cast<std::streamsize>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<size_t>(size));
    if (size > 0 && !file.read(reinterpret_cast<char *>(bytes.data()), size)) {
        return {};
    }
    return bytes;
}

/// TIFF block with one IFD0 entry: the orientation tag and `value`.
std::vector<std::uint8_t> tiff_block(std::uint16_t value, bool little_endian) {
    std::vector<std::uint8_t> tiff;
    tiff.reserve(26);
    const auto u16 = [&](std::uint16_t v) {
        if (little_endian) {
            tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
            tiff.push_back(static_cast<std::uint8_t>(v >> 8));
        } else {
            tiff.push_back(static_cast<std::uint8_t>(v >> 8));
            tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
        }
    };
    const auto u32 = [&](std::uint32_t v) {
        if (little_endian) {
            u16(static_cast<std::uint16_t>(v & 0xFFFF));
            u16(static_cast<std::uint16_t>(v >> 16));
        } else {
            u16(static_cast<std::uint16_t>(v >> 16));
            u16(static_cast<std::uint16_t>(v & 0xFFFF));
        }
    };

    if (little_endian) {
        tiff.insert(tiff.end(), {'I', 'I'});
    } else {
        tiff.insert(tiff.end(), {'M', 'M'});
    }
    u16(42);
    u32(8);      // IFD0 offset
    u16(1);      // one entry
    u16(0x0112); // orientation
    u16(3);      // SHORT
    u32(1);      // one value
    u16(value);
    u16(0); // value field padding
    u32(0); // no next IFD
    return tiff;
}

/// Insert an APP1 Exif segment directly after the JPEG SOI.
std::vector<std::uint8_t> jpeg_with_orientation(std::vector<std::uint8_t> jpeg, std::uint16_t value,
                                                bool little_endian) {
    EXPECT_GE(jpeg.size(), 2U);
    const auto tiff = tiff_block(value, little_endian);
    std::vector<std::uint8_t> segment = {0xFF, 0xE1};
    const auto length = static_cast<std::uint16_t>(2 + 6 + tiff.size());
    segment.push_back(static_cast<std::uint8_t>(length >> 8));
    segment.push_back(static_cast<std::uint8_t>(length & 0xFF));
    segment.insert(segment.end(), {'E', 'x', 'i', 'f', 0, 0});
    segment.insert(segment.end(), tiff.begin(), tiff.end());

    std::vector<std::uint8_t> out(jpeg.begin(), jpeg.begin() + 2); // SOI
    out.insert(out.end(), segment.begin(), segment.end());
    out.insert(out.end(), jpeg.begin() + 2, jpeg.end());
    return out;
}

std::vector<std::uint8_t> png_with_orientation(std::uint16_t value, bool little_endian) {
    const auto tiff = tiff_block(value, little_endian);
    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    png.reserve(png.size() + 12 + tiff.size() + 12);
    const auto push_be32 = [&](std::vector<std::uint8_t> &target, std::uint32_t v) {
        target.push_back(static_cast<std::uint8_t>(v >> 24));
        target.push_back(static_cast<std::uint8_t>(v >> 16));
        target.push_back(static_cast<std::uint8_t>(v >> 8));
        target.push_back(static_cast<std::uint8_t>(v));
    };
    push_be32(png, static_cast<std::uint32_t>(tiff.size()));
    png.insert(png.end(), {'e', 'X', 'I', 'f'});
    png.insert(png.end(), tiff.begin(), tiff.end());
    push_be32(png, 0); // CRC unchecked
    push_be32(png, 0); // IEND length
    png.insert(png.end(), {'I', 'E', 'N', 'D'});
    push_be32(png, 0);
    return png;
}

Image make_image(int width, int height) {
    Image image;
    image.resize(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto index = static_cast<std::uint8_t>(y * width + x);
            const size_t offset = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
            image.bgr[offset + 0] = index;
            image.bgr[offset + 1] = static_cast<std::uint8_t>(index + 100);
            image.bgr[offset + 2] = static_cast<std::uint8_t>(index + 200);
        }
    }
    return image;
}

std::array<std::uint8_t, 3> pixel_at(const Image &image, int x, int y) {
    const size_t offset = (static_cast<size_t>(y) * static_cast<size_t>(image.width) + static_cast<size_t>(x)) * 3;
    return {image.bgr[offset], image.bgr[offset + 1], image.bgr[offset + 2]};
}

} // namespace

TEST(ExifOrientationParse, JpegBothByteOrders) {
    std::vector<std::uint8_t> jpeg = {0xFF, 0xD8, 0xFF, 0xD9};
    for (std::uint16_t value = 1; value <= 8; ++value) {
        EXPECT_EQ(rfdetr::media::read_exif_orientation(jpeg_with_orientation(jpeg, value, true)), value)
            << "little-endian " << value;
        EXPECT_EQ(rfdetr::media::read_exif_orientation(jpeg_with_orientation(jpeg, value, false)), value)
            << "big-endian " << value;
    }
}

TEST(ExifOrientationParse, PngExifChunk) {
    for (std::uint16_t value = 1; value <= 8; ++value) {
        EXPECT_EQ(rfdetr::media::read_exif_orientation(png_with_orientation(value, true)), value);
        EXPECT_EQ(rfdetr::media::read_exif_orientation(png_with_orientation(value, false)), value);
    }
}

TEST(ExifOrientationParse, MissingMalformedOrOutOfRangeIsUpright) {
    const std::vector<std::uint8_t> plain_jpeg = {0xFF, 0xD8, 0xFF, 0xD9};
    EXPECT_EQ(rfdetr::media::read_exif_orientation(plain_jpeg), 1);

    // Truncated APP1: the declared length runs past the buffer.
    const auto tagged = jpeg_with_orientation(plain_jpeg, 6, true);
    const std::vector<std::uint8_t> truncated(tagged.begin(), tagged.begin() + 8);
    EXPECT_EQ(rfdetr::media::read_exif_orientation(truncated), 1);

    // A tag value outside 1-8 is not a valid orientation.
    EXPECT_EQ(rfdetr::media::read_exif_orientation(jpeg_with_orientation(plain_jpeg, 0, true)), 1);
    EXPECT_EQ(rfdetr::media::read_exif_orientation(jpeg_with_orientation(plain_jpeg, 9, true)), 1);

    // Empty input and an unrelated container.
    EXPECT_EQ(rfdetr::media::read_exif_orientation({}), 1);
    const std::vector<std::uint8_t> gif = {'G', 'I', 'F', '8', '9', 'a'};
    EXPECT_EQ(rfdetr::media::read_exif_orientation(gif), 1);
}

TEST(ExifOrientationApply, TransposesMatchTheDocumentedCorners) {
    const auto source = make_image(3, 2); // 3 wide, 2 tall
    const auto at = [&](int x, int y) { return pixel_at(source, x, y); };

    struct Case {
        int orientation;
        int width;
        int height;
        std::array<std::array<std::uint8_t, 3>, 2> corners; // (0,0) then (out_w-1, 0)
    };
    const std::array<Case, 7> cases = {{
        {2, 3, 2, {at(2, 0), at(0, 0)}},
        {3, 3, 2, {at(2, 1), at(0, 1)}},
        {4, 3, 2, {at(0, 1), at(2, 1)}},
        {5, 2, 3, {at(0, 0), at(0, 1)}},
        {6, 2, 3, {at(0, 1), at(0, 0)}},
        {7, 2, 3, {at(2, 1), at(2, 0)}},
        {8, 2, 3, {at(2, 0), at(2, 1)}},
    }};

    for (const auto &test_case : cases) {
        auto image = source;
        rfdetr::media::apply_orientation(image, test_case.orientation);
        EXPECT_EQ(image.width, test_case.width) << "orientation " << test_case.orientation;
        EXPECT_EQ(image.height, test_case.height) << "orientation " << test_case.orientation;
        EXPECT_EQ(pixel_at(image, 0, 0), test_case.corners[0]) << "orientation " << test_case.orientation;
        EXPECT_EQ(pixel_at(image, test_case.width - 1, 0), test_case.corners[1])
            << "orientation " << test_case.orientation;
    }
}

TEST(ExifOrientationApply, UprightAndInvalidAreNoOps) {
    const auto source = make_image(3, 2);
    for (const int orientation : {1, 0, 9, -1}) {
        auto image = source;
        rfdetr::media::apply_orientation(image, orientation);
        EXPECT_EQ(image.width, source.width);
        EXPECT_EQ(image.height, source.height);
        EXPECT_EQ(image.bgr, source.bgr);
    }

    Image empty;
    rfdetr::media::apply_orientation(empty, 6);
    EXPECT_TRUE(empty.empty());
}

TEST(ExifOrientationLoad, TaggedJpegLoadsUpright) {
    const auto dir = std::filesystem::path(::testing::TempDir()) / "rfdetr_exif_orientation";
    std::filesystem::create_directories(dir);
    const auto upright_path = dir / "upright.jpg";
    const auto tagged_path = dir / "tagged.jpg";

    const auto upright_source = make_image(8, 6);
    ASSERT_TRUE(rfdetr::media::save_image(upright_source, upright_path));

    const auto encoded = read_bytes(upright_path);
    ASSERT_FALSE(encoded.empty());
    write_bytes(tagged_path, jpeg_with_orientation(encoded, 6, true));

    const auto upright = rfdetr::media::load_image(upright_path);
    const auto tagged = rfdetr::media::load_image(tagged_path);
    ASSERT_FALSE(upright.empty());
    ASSERT_FALSE(tagged.empty());

    // Orientation 6 swaps the axes: the file is stored 8x6 and displays 6x8.
    EXPECT_EQ(upright.width, 8);
    EXPECT_EQ(upright.height, 6);
    EXPECT_EQ(tagged.width, 6);
    EXPECT_EQ(tagged.height, 8);

    auto expected = upright;
    rfdetr::media::apply_orientation(expected, 6);
    ASSERT_EQ(tagged.bgr, expected.bgr);

    std::filesystem::remove_all(dir);
}
