#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace jaw {

enum class LogLevel : uint8_t {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3
};

class Logger {
public:
    static Logger& instance();

    void configure_file(const std::string& path, size_t max_bytes = 5 * 1024 * 1024);
    void set_min_level(LogLevel level);
    void log(LogLevel level, const char* tag, const std::string& message);

    void info(const char* tag, const std::string& msg) { log(LogLevel::Info, tag, msg); }
    void warn(const char* tag, const std::string& msg) { log(LogLevel::Warn, tag, msg); }
    void error(const char* tag, const std::string& msg) { log(LogLevel::Error, tag, msg); }
    void debug(const char* tag, const std::string& msg) { log(LogLevel::Debug, tag, msg); }

    std::vector<std::string> recent_lines(size_t max_lines = 120) const;
    uint64_t version() const;
    void clear_recent();
    std::string file_path() const;

private:
    Logger() = default;
    void write_line_locked(const std::string& line);
    void rotate_if_needed_locked();

    mutable std::mutex mutex_;
    std::string file_path_;
    size_t max_bytes_ = 5 * 1024 * 1024;
    LogLevel min_level_ = LogLevel::Info;
    std::deque<std::string> ring_;
    size_t max_ring_ = 250;
    uint64_t version_ = 0;
};

} // namespace jaw
