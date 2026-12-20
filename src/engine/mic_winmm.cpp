#include "engine/mic_winmm.hpp"

#include <windows.h>
#include <mmsystem.h>

#include <array>
#include <mutex>
#include <vector>

namespace jaw {

namespace {

constexpr int kSampleRate = 16000;
constexpr int kNumBuffers = 4;
constexpr int kBufferSamples = 320; // 20 ms chunks

} // namespace

struct MicWinMM::Impl {
    HWAVEIN handle = nullptr;
    std::array<WAVEHDR, kNumBuffers> headers{};
    std::array<std::vector<int16_t>, kNumBuffers> buffers{};
    AudioLevelEnvelope envelope;
    std::atomic<bool> stopping{false};
    std::atomic<float>* level_out = nullptr;

    static void CALLBACK wave_callback(
        HWAVEIN hwi,
        UINT msg,
        DWORD_PTR instance,
        DWORD_PTR param1,
        DWORD_PTR /*param2*/) {
        if (msg != WIM_DATA || !instance || !param1) return;
        auto* self = reinterpret_cast<Impl*>(instance);
        if (self->stopping.load()) return;

        auto* hdr = reinterpret_cast<WAVEHDR*>(param1);
        const size_t sample_count = static_cast<size_t>(hdr->dwBytesRecorded / sizeof(int16_t));
        const float lvl = self->envelope.update_pcm16(
            reinterpret_cast<const int16_t*>(hdr->lpData), sample_count);
        if (self->level_out) {
            self->level_out->store(lvl);
        }
        if (!self->stopping.load() && hwi) {
            hdr->dwBytesRecorded = 0;
            waveInAddBuffer(hwi, hdr, sizeof(WAVEHDR));
        }
    }
};

MicWinMM::MicWinMM() : impl_(new Impl()) {
    impl_->level_out = &level_;
}

MicWinMM::~MicWinMM() {
    stop();
    delete impl_;
    impl_ = nullptr;
}

bool MicWinMM::start() {
    stop();
    if (!impl_) return false;
    impl_->stopping.store(false);
    impl_->envelope.reset();
    level_.store(0.0f);

    WAVEFORMATEX fmt{};
    fmt.wFormatTag = WAVE_FORMAT_PCM;
    fmt.nChannels = 1;
    fmt.nSamplesPerSec = kSampleRate;
    fmt.wBitsPerSample = 16;
    fmt.nBlockAlign = static_cast<WORD>(fmt.nChannels * (fmt.wBitsPerSample / 8));
    fmt.nAvgBytesPerSec = fmt.nSamplesPerSec * fmt.nBlockAlign;

    if (waveInOpen(&impl_->handle, WAVE_MAPPER, &fmt,
                   reinterpret_cast<DWORD_PTR>(&Impl::wave_callback),
                   reinterpret_cast<DWORD_PTR>(impl_),
                   CALLBACK_FUNCTION) != MMSYSERR_NOERROR) {
        impl_->handle = nullptr;
        return false;
    }

    for (int i = 0; i < kNumBuffers; ++i) {
        impl_->buffers[static_cast<size_t>(i)].assign(kBufferSamples, 0);
        auto& hdr = impl_->headers[static_cast<size_t>(i)];
        hdr = {};
        hdr.lpData = reinterpret_cast<LPSTR>(impl_->buffers[static_cast<size_t>(i)].data());
        hdr.dwBufferLength = static_cast<DWORD>(kBufferSamples * sizeof(int16_t));
        waveInPrepareHeader(impl_->handle, &hdr, sizeof(WAVEHDR));
        waveInAddBuffer(impl_->handle, &hdr, sizeof(WAVEHDR));
    }

    if (waveInStart(impl_->handle) != MMSYSERR_NOERROR) {
        stop();
        return false;
    }
    active_.store(true);
    return true;
}

void MicWinMM::stop() {
    active_.store(false);
    level_.store(0.0f);
    if (!impl_ || !impl_->handle) return;

    impl_->stopping.store(true);
    waveInStop(impl_->handle);
    waveInReset(impl_->handle);
    for (int i = 0; i < kNumBuffers; ++i) {
        auto& hdr = impl_->headers[static_cast<size_t>(i)];
        if (hdr.dwFlags & WHDR_PREPARED) {
            waveInUnprepareHeader(impl_->handle, &hdr, sizeof(WAVEHDR));
        }
    }
    waveInClose(impl_->handle);
    impl_->handle = nullptr;
}

} // namespace jaw
