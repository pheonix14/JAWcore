#include "core/logger.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace jaw {

namespace {

const char* level_str(LogLevel lvl) {
    switch (lvl) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info: return "INFO";
        case LogLevel::Warn: return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO";
}

std::string format_timestamp() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d",
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
                  static_cast<int>(ms.count()));
    return std::string(buf);
}

} // namespace

Logger& Logger::instance() {
    static Logger g_logger;
    return g_logger;
}

void Logger::configure_file(const std::string& path, size_t max_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    file_path_ = path;
    max_bytes_ = max_bytes > 4096 ? max_bytes : 4096;
    if (!file_path_.empty()) {
        std::error_code ec;
        const std::filesystem::path p(file_path_);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    }
}

void Logger::set_min_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_level_ = level;
}

void Logger::rotate_if_needed_locked() {
    if (file_path_.empty()) return;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(file_path_, ec);
    if (!ec && sz >= max_bytes_) {
        const std::string backup = file_path_ + ".1";
        std::filesystem::remove(backup, ec);
        std::filesystem::rename(file_path_, backup, ec);
    }
}

void Logger::write_line_locked(const std::string& line) {
    ring_.push_back(line);
    while (ring_.size() > max_ring_) {
        ring_.pop_front();
    }
    ++version_;

    if (!file_path_.empty()) {
        rotate_if_needed_locked();
        std::ofstream ofs(file_path_, std::ios::app | std::ios::binary);
        if (ofs.good()) {
            ofs << line << "\r\n";
        }
    }
}

void Logger::log(LogLevel level, const char* tag, const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (static_cast<int>(level) < static_cast<int>(min_level_)) {
        return;
    }
    const std::string line = "[" + format_timestamp() + "] [" + level_str(level) + "] [" +
                             (tag ? tag : "APP") + "] " + message;
    write_line_locked(line);
}

std::vector<std::string> Logger::recent_lines(size_t max_lines) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    const size_t start = ring_.size() > max_lines ? (ring_.size() - max_lines) : 0;
    out.reserve(ring_.size() - start);
    for (size_t i = start; i < ring_.size(); ++i) {
        out.push_back(ring_[i]);
    }
    return out;
}

uint64_t Logger::version() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return version_;
}

void Logger::clear_recent() {
    std::lock_guard<std::mutex> lock(mutex_);
    ring_.clear();
    ++version_;
}

std::string Logger::file_path() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return file_path_;
}

} // namespace jaw
