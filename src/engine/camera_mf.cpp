#include "engine/camera_mf.hpp"

#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace jaw {

namespace {

std::string wide_to_utf8(const wchar_t* ws) {
    if (!ws) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}

template <typename T>
void safe_release(T*& ptr) {
    if (ptr) {
        ptr->Release();
        ptr = nullptr;
    }
}

struct ComMfGuard {
    bool com_ok = false;
    bool mf_ok = false;
    ComMfGuard() {
        const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        com_ok = SUCCEEDED(hr_com);
        mf_ok = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
    }
    ~ComMfGuard() {
        if (mf_ok) MFShutdown();
        if (com_ok) CoUninitialize();
    }
};

} // namespace

struct CameraMF::Impl {
    bool mf_started = false;
    bool com_inited = false;
    IMFMediaSource* source = nullptr;
    IMFSourceReader* reader = nullptr;
};

CameraMF::CameraMF() : impl_(new Impl()) {}

CameraMF::~CameraMF() {
    close();
    delete impl_;
    impl_ = nullptr;
}

std::vector<CameraInfo> CameraMF::enumerate_cameras() {
    std::vector<CameraInfo> result;
    ComMfGuard guard;
    if (!guard.mf_ok) return result;

    IMFAttributes* attrs = nullptr;
    if (FAILED(MFCreateAttributes(&attrs, 1))) return result;
    if (FAILED(attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                              MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))) {
        safe_release(attrs);
        return result;
    }

    IMFActivate** devices = nullptr;
    UINT32 count = 0;
    if (SUCCEEDED(MFEnumDeviceSources(attrs, &devices, &count))) {
        for (UINT32 i = 0; i < count; ++i) {
            wchar_t* name = nullptr;
            UINT32 len = 0;
            std::string label = "Camera " + std::to_string(i);
            if (SUCCEEDED(devices[i]->GetAllocatedString(
                    MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &name, &len)) &&
                name) {
                label = wide_to_utf8(name);
                CoTaskMemFree(name);
            }
            result.push_back({static_cast<int>(i), label});
            safe_release(devices[i]);
        }
        CoTaskMemFree(devices);
    }
    safe_release(attrs);
    return result;
}

bool CameraMF::open(int device_index, int preferred_width, int preferred_height) {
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
        last_error_ = "Media Foundation startup failed.";
        close();
        return false;
    }
    impl_->mf_started = true;

    IMFAttributes* enum_attrs = nullptr;
    HRESULT hr = MFCreateAttributes(&enum_attrs, 1);
    if (SUCCEEDED(hr)) {
        hr = enum_attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                                 MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    }
    if (FAILED(hr)) {
        safe_release(enum_attrs);
        last_error_ = "Failed to create camera enumeration attributes.";
        close();
        return false;
    }

    IMFActivate** devices = nullptr;
    UINT32 count = 0;
    hr = MFEnumDeviceSources(enum_attrs, &devices, &count);
    safe_release(enum_attrs);
    if (FAILED(hr) || count == 0) {
        last_error_ = "No webcam devices found.";
        close();
        return false;
    }

    if (device_index < 0 || static_cast<UINT32>(device_index) >= count) {
        for (UINT32 i = 0; i < count; ++i) safe_release(devices[i]);
        CoTaskMemFree(devices);
        last_error_ = "Selected camera index out of range.";
        close();
        return false;
    }

    wchar_t* name = nullptr;
    UINT32 name_len = 0;
    if (SUCCEEDED(devices[device_index]->GetAllocatedString(
            MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &name, &name_len)) &&
        name) {
        device_name_ = wide_to_utf8(name);
        CoTaskMemFree(name);
    } else {
        device_name_ = "Camera " + std::to_string(device_index);
    }

    hr = devices[device_index]->ActivateObject(__uuidof(IMFMediaSource),
                                               reinterpret_cast<void**>(&impl_->source));
    for (UINT32 i = 0; i < count; ++i) safe_release(devices[i]);
    CoTaskMemFree(devices);

    if (FAILED(hr) || !impl_->source) {
        last_error_ = "Failed to activate camera: " + device_name_;
        close();
        return false;
    }

    IMFAttributes* reader_attrs = nullptr;
    hr = MFCreateAttributes(&reader_attrs, 1);
    if (SUCCEEDED(hr)) {
        hr = reader_attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    }
    if (SUCCEEDED(hr)) {
        hr = MFCreateSourceReaderFromMediaSource(impl_->source, reader_attrs, &impl_->reader);
    }
    safe_release(reader_attrs);
    if (FAILED(hr) || !impl_->reader) {
        last_error_ = "Failed to create Media Foundation source reader.";
        close();
        return false;
    }

    IMFMediaType* rgb_type = nullptr;
    hr = MFCreateMediaType(&rgb_type);
    if (SUCCEEDED(hr)) {
        rgb_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        rgb_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
        MFSetAttributeSize(rgb_type, MF_MT_FRAME_SIZE,
                           static_cast<UINT32>(preferred_width),
                           static_cast<UINT32>(preferred_height));
        hr = impl_->reader->SetCurrentMediaType(
            static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, rgb_type);
    }
    safe_release(rgb_type);

    if (FAILED(hr)) {
        // Fallback: negotiate RGB32 without forcing frame size
        IMFMediaType* fallback_type = nullptr;
        hr = MFCreateMediaType(&fallback_type);
        if (SUCCEEDED(hr)) {
            fallback_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
            fallback_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
            hr = impl_->reader->SetCurrentMediaType(
                static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, fallback_type);
        }
        safe_release(fallback_type);
        if (FAILED(hr)) {
            last_error_ = "Camera could not negotiate RGB32 video output.";
            close();
            return false;
        }
    }

    IMFMediaType* current = nullptr;
    hr = impl_->reader->GetCurrentMediaType(
        static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &current);
    if (FAILED(hr) || !current) {
        last_error_ = "Failed to query negotiated camera format.";
        close();
        return false;
    }

    UINT32 w = 0, h = 0;
    MFGetAttributeSize(current, MF_MT_FRAME_SIZE, &w, &h);
    UINT32 raw_stride = 0;
    if (SUCCEEDED(current->GetUINT32(MF_MT_DEFAULT_STRIDE, &raw_stride))) {
        stride_ = static_cast<long>(static_cast<int32_t>(raw_stride));
    } else {
        stride_ = static_cast<long>(w * 4);
    }
    safe_release(current);

    if (w == 0 || h == 0) {
        last_error_ = "Camera reported invalid frame dimensions.";
        close();
        return false;
    }
    width_ = static_cast<int>(w);
    height_ = static_cast<int>(h);
    open_ = true;
    return true;
}

void CameraMF::close() {
    open_ = false;
    width_ = 0;
    height_ = 0;
    stride_ = 0;
    if (impl_) {
        safe_release(impl_->reader);
        if (impl_->source) {
            impl_->source->Shutdown();
            safe_release(impl_->source);
        }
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

bool CameraMF::read_frame(CameraFrame& out_frame, bool mirror_horizontal) {
    if (!open_ || !impl_->reader) return false;

    DWORD stream_idx = 0;
    DWORD flags = 0;
    LONGLONG ts = 0;
    IMFSample* sample = nullptr;
    const HRESULT hr = impl_->reader->ReadSample(
        static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
        0,
        &stream_idx,
        &flags,
        &ts,
        &sample);

    if (FAILED(hr) || (flags & (MF_SOURCE_READERF_ENDOFSTREAM | MF_SOURCE_READERF_ERROR))) {
        safe_release(sample);
        if (flags & MF_SOURCE_READERF_ERROR) {
            last_error_ = "Camera read error (device may be disconnected).";
        }
        return false;
    }
    if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
        IMFMediaType* current = nullptr;
        if (SUCCEEDED(impl_->reader->GetCurrentMediaType(
                static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &current)) && current) {
            UINT32 nw = 0, nh = 0;
            MFGetAttributeSize(current, MF_MT_FRAME_SIZE, &nw, &nh);
            UINT32 raw_stride = 0;
            if (SUCCEEDED(current->GetUINT32(MF_MT_DEFAULT_STRIDE, &raw_stride))) {
                stride_ = static_cast<long>(static_cast<int32_t>(raw_stride));
            } else {
                stride_ = static_cast<long>(nw * 4);
            }
            if (nw > 0 && nh > 0) {
                width_ = static_cast<int>(nw);
                height_ = static_cast<int>(nh);
            }
            safe_release(current);
        }
    }
    if (!sample) {
        return false;
    }

    IMFMediaBuffer* buffer = nullptr;
    if (FAILED(sample->ConvertToContiguousBuffer(&buffer)) || !buffer) {
        safe_release(sample);
        return false;
    }

    BYTE* data = nullptr;
    DWORD max_len = 0, cur_len = 0;
    if (FAILED(buffer->Lock(&data, &max_len, &cur_len)) || !data) {
        safe_release(buffer);
        safe_release(sample);
        return false;
    }

    bool copied = false;
    const int w = width_;
    const int h = height_;
    const long abs_stride = std::abs(stride_ != 0 ? stride_ : static_cast<long>(w * 4));
    const bool bottom_up = stride_ < 0;
    if (w > 0 && h > 0 && cur_len >= static_cast<DWORD>(abs_stride * h)) {
        out_frame.width = w;
        out_frame.height = h;
        out_frame.rgb24.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);

        for (int y = 0; y < h; ++y) {
            const int src_y = bottom_up ? (h - 1 - y) : y;
            const BYTE* row = data + static_cast<size_t>(src_y) * static_cast<size_t>(abs_stride);
            uint8_t* dst = out_frame.rgb24.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
            for (int x = 0; x < w; ++x) {
                const int sx = mirror_horizontal ? (w - 1 - x) : x;
                // Windows RGB32 layout is B, G, R, X
                dst[x * 3 + 0] = row[sx * 4 + 2];
                dst[x * 3 + 1] = row[sx * 4 + 1];
                dst[x * 3 + 2] = row[sx * 4 + 0];
            }
        }
        copied = true;
    }

    buffer->Unlock();
    safe_release(buffer);
    safe_release(sample);
    return copied;
}

} // namespace jaw
