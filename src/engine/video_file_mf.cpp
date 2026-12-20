#include "engine/video_file_mf.hpp"

#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <cstdlib>

namespace jaw {

namespace {

std::wstring utf8_to_wide_v(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

template <typename T>
void release_v(T*& p) {
    if (p) {
        p->Release();
        p = nullptr;
    }
}

} // namespace

struct VideoFileMF::Impl {
    bool com_inited = false;
    bool mf_started = false;
    IMFSourceReader* reader = nullptr;
};

VideoFileMF::VideoFileMF() : impl_(new Impl()) {}

VideoFileMF::~VideoFileMF() {
    close();
    delete impl_;
    impl_ = nullptr;
}

bool VideoFileMF::open(const std::string& path) {
    close();
    last_error_.clear();

    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (SUCCEEDED(hr_com)) {
        impl_->com_inited = true;
    } else if (hr_com != RPC_E_CHANGED_MODE) {
        last_error_ = "COM initialization failed.";
        return false;
    }

    if (FAILED(MFStartup(MF_VERSION, MFSTARTUP_LITE))) {
        last_error_ = "MFStartup failed.";
        close();
        return false;
    }
    impl_->mf_started = true;

    IMFAttributes* attrs = nullptr;
    HRESULT hr = MFCreateAttributes(&attrs, 1);
    if (SUCCEEDED(hr)) {
        hr = attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    }
    if (SUCCEEDED(hr)) {
        hr = MFCreateSourceReaderFromURL(utf8_to_wide_v(path).c_str(), attrs, &impl_->reader);
    }
    release_v(attrs);
    if (FAILED(hr) || !impl_->reader) {
        last_error_ = "Failed to open video file: " + path;
        close();
        return false;
    }

    IMFMediaType* rgb_type = nullptr;
    hr = MFCreateMediaType(&rgb_type);
    if (SUCCEEDED(hr)) {
        rgb_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        rgb_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
        hr = impl_->reader->SetCurrentMediaType(
            static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, rgb_type);
    }
    release_v(rgb_type);
    if (FAILED(hr)) {
        last_error_ = "Failed to negotiate RGB32 video decoder output.";
        close();
        return false;
    }

    IMFMediaType* current = nullptr;
    hr = impl_->reader->GetCurrentMediaType(
        static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &current);
    if (FAILED(hr) || !current) {
        last_error_ = "Failed to query video format.";
        close();
        return false;
    }

    UINT32 w = 0, h = 0, num = 0, den = 0;
    MFGetAttributeSize(current, MF_MT_FRAME_SIZE, &w, &h);
    if (SUCCEEDED(MFGetAttributeRatio(current, MF_MT_FRAME_RATE, &num, &den)) && den > 0) {
        fps_ = static_cast<float>(num) / static_cast<float>(den);
    } else {
        fps_ = 30.0f;
    }
    UINT32 raw_stride = 0;
    if (SUCCEEDED(current->GetUINT32(MF_MT_DEFAULT_STRIDE, &raw_stride))) {
        stride_ = static_cast<long>(static_cast<int32_t>(raw_stride));
    } else {
        stride_ = static_cast<long>(w * 4);
    }
    release_v(current);

    if (w == 0 || h == 0) {
        last_error_ = "Video reported zero dimensions.";
        close();
        return false;
    }
    width_ = static_cast<int>(w);
    height_ = static_cast<int>(h);
    return true;
}

void VideoFileMF::close() {
    width_ = 0;
    height_ = 0;
    stride_ = 0;
    if (impl_) {
        release_v(impl_->reader);
        if (impl_->mf_started) {
            MFShutdown();
            impl_->mf_started = false;
        }
        if (impl_->com_inited) {
            CoUninitialize();
            impl_->com_inited = false;
        }
    }
}

bool VideoFileMF::read_frame(CameraFrame& out_frame, double& out_timestamp_sec) {
    if (!impl_ || !impl_->reader) return false;
    DWORD stream_idx = 0, flags = 0;
    LONGLONG ts_100ns = 0;
    IMFSample* sample = nullptr;
    const HRESULT hr = impl_->reader->ReadSample(
        static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
        0, &stream_idx, &flags, &ts_100ns, &sample);
    if (FAILED(hr) || (flags & (MF_SOURCE_READERF_ENDOFSTREAM | MF_SOURCE_READERF_ERROR))) {
        release_v(sample);
        return false;
    }
    if (!sample) return false;

    IMFMediaBuffer* buf = nullptr;
    if (FAILED(sample->ConvertToContiguousBuffer(&buf)) || !buf) {
        release_v(sample);
        return false;
    }

    BYTE* data = nullptr;
    DWORD max_len = 0, cur_len = 0;
    bool copied = false;
    if (SUCCEEDED(buf->Lock(&data, &max_len, &cur_len)) && data) {
        const long abs_stride = std::abs(stride_ != 0 ? stride_ : static_cast<long>(width_ * 4));
        const bool bottom_up = stride_ < 0;
        if (cur_len >= static_cast<DWORD>(abs_stride * height_)) {
            out_frame.width = width_;
            out_frame.height = height_;
            out_frame.rgb24.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3u);
            for (int y = 0; y < height_; ++y) {
                const int sy = bottom_up ? (height_ - 1 - y) : y;
                const BYTE* row = data + static_cast<size_t>(sy) * static_cast<size_t>(abs_stride);
                uint8_t* dst = out_frame.rgb24.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 3u;
                for (int x = 0; x < width_; ++x) {
                    dst[x * 3 + 0] = row[x * 4 + 2];
                    dst[x * 3 + 1] = row[x * 4 + 1];
                    dst[x * 3 + 2] = row[x * 4 + 0];
                }
            }
            out_timestamp_sec = static_cast<double>(ts_100ns) / 1e7;
            copied = true;
        }
        buf->Unlock();
    }
    release_v(buf);
    release_v(sample);
    return copied;
}

} // namespace jaw
