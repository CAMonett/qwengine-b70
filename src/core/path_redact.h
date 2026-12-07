#pragma once

// Display/log helper: replaces occurrences of the current user's $HOME directory prefix with "~"
// so generated logs, benchmark tables, and error messages never leak local usernames/home paths.

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

namespace qwengine {

[[nodiscard]] inline std::string redact_home_in_text(std::string_view text) {
    const char* home_env = std::getenv("HOME");
    if (home_env == nullptr || home_env[0] == '\0') return std::string(text);
    std::string_view home(home_env);
    while (home.size() > 1 && home.back() == '/') home.remove_suffix(1);
    if (home.size() <= 1) return std::string(text);  // never redact root "/"

    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t hit = text.find(home, pos);
        if (hit == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        const std::size_t after = hit + home.size();
        const bool start_ok =
            (hit == 0) || text[hit - 1] == ' ' || text[hit - 1] == '\t' ||
            text[hit - 1] == '\n' || text[hit - 1] == '=' || text[hit - 1] == ':' ||
            text[hit - 1] == '"' || text[hit - 1] == '\'' || text[hit - 1] == '(' ||
            text[hit - 1] == '[' || text[hit - 1] == ',';
        const bool end_ok =
            (after == text.size()) || text[after] == '/' || text[after] == ' ' ||
            text[after] == '\t' || text[after] == '\n' || text[after] == '"' ||
            text[after] == '\'' || text[after] == ')' || text[after] == ']' ||
            text[after] == ',' || text[after] == ';';
        if (start_ok && end_ok) {
            out.append(text.substr(pos, hit - pos));
            out.push_back('~');
            pos = after;
        } else {
            out.append(text.substr(pos, after - pos));
            pos = after;
        }
    }
    return out;
}

[[nodiscard]] inline std::string redact_home_path(const std::filesystem::path& path) {
    return redact_home_in_text(path.string());
}

}  // namespace qwengine
