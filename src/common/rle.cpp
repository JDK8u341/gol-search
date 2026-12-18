#include "golx/common/rle.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace golx {
namespace {

inline std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

bool try_parse_header_line(const std::string& line, int& header_w, int& header_h,
                           std::string* rule_out) {
    std::string lower = to_lower_copy(line);
    if (lower.find('x') == std::string::npos || lower.find('=') == std::string::npos) {
        return false;
    }

    // Split by ','
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= line.size()) {
        size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            parts.push_back(trim_copy(line.substr(start)));
            break;
        }
        parts.push_back(trim_copy(line.substr(start, comma - start)));
        start = comma + 1;
    }

    bool saw_x = false;
    bool saw_y = false;
    for (const std::string& part : parts) {
        size_t eq = part.find('=');
        if (eq == std::string::npos) continue;
        std::string key = to_lower_copy(trim_copy(part.substr(0, eq)));
        std::string val = trim_copy(part.substr(eq + 1));
        if (key == "x" && !val.empty()) {
            size_t pos = 0;
            try {
                header_w = std::stoi(val, &pos);
                if (pos != val.size()) {
                    throw std::invalid_argument("Invalid RLE x header dimension: " + val);
                }
                saw_x = true;
            } catch (const std::invalid_argument&) {
                throw;
            } catch (...) {
                throw std::invalid_argument("Invalid RLE x header dimension: " + val);
            }
        } else if (key == "y" && !val.empty()) {
            size_t pos = 0;
            try {
                header_h = std::stoi(val, &pos);
                if (pos != val.size()) {
                    throw std::invalid_argument("Invalid RLE y header dimension: " + val);
                }
                saw_y = true;
            } catch (const std::invalid_argument&) {
                throw;
            } catch (...) {
                throw std::invalid_argument("Invalid RLE y header dimension: " + val);
            }
        } else if (key == "rule" && !val.empty()) {
            if (rule_out) {
                *rule_out = val;
            }
        }
    }
    if (saw_x && saw_y) {
        if (header_w <= 0 || header_h <= 0) {
            throw std::invalid_argument("Invalid RLE header dimensions: x and y must be positive");
        }
        return true;
    }
    return false;
}

std::string encode_multistate_token(uint8_t state) {
    if (state == 0) return ".";
    if (state <= 24) {
        return std::string(1, static_cast<char>('A' + (state - 1)));
    }
    int v = static_cast<int>(state) - 1;
    char low = static_cast<char>('A' + (v % 24));
    v /= 24;
    std::string prefix;
    while (v > 0) {
        int rem = (v - 1) % 10;
        prefix.push_back(static_cast<char>('p' + rem));
        v = (v - 1) / 10;
    }
    std::reverse(prefix.begin(), prefix.end());
    prefix.push_back(low);
    return prefix;
}

}  // namespace

Pattern2D parse_rle(const std::string& text, std::string* rule_out) {
    Pattern2D pat{};
    int header_w = 0;
    int header_h = 0;
    bool has_header = false;
    bool has_multistate = false;

    std::string body;
    body.reserve(text.size());

    std::istringstream iss(text);
    std::string line;
    bool body_started = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::string trimmed = trim_copy(line);
        if (trimmed.empty()) continue;

        if (!body_started && trimmed[0] == '#') {
            if (trimmed.size() >= 2 && (trimmed[1] == 'r' || trimmed[1] == 'R') && rule_out) {
                std::string r = trim_copy(trimmed.substr(2));
                if (!r.empty()) *rule_out = r;
            }
            continue;
        }
        if (!body_started && !has_header) {
            if (try_parse_header_line(trimmed, header_w, header_h, rule_out)) {
                has_header = true;
                continue;
            }
        }
        if (trimmed[0] == '#') {
            continue;
        }
        body_started = true;
        body.append(trimmed);
    }

    int x = 0;
    int y = 0;
    int run = 0;
    int max_x = -1;
    int max_y = -1;
    std::vector<uint8_t> states;
    bool saw_body_token = false;

    for (size_t i = 0; i < body.size(); ++i) {
        char ch = body[i];
        if (std::isspace(static_cast<unsigned char>(ch))) {
            continue;
        }
        if (ch >= '0' && ch <= '9') {
            run = run * 10 + (ch - '0');
            continue;
        }

        int count = (run > 0) ? run : 1;
        run = 0;

        if (ch == '!') {
            saw_body_token = true;
            break;
        } else if (ch == '$') {
            saw_body_token = true;
            y += count;
            x = 0;
        } else if (ch == 'b' || ch == '.') {
            saw_body_token = true;
            x += count;
        } else if (ch == 'o') {
            saw_body_token = true;
            for (int k = 0; k < count; ++k) {
                pat.cells.emplace_back(x, y);
                states.push_back(1);
                if (x > max_x) max_x = x;
                if (y > max_y) max_y = y;
                ++x;
            }
        } else if (ch >= 'A' && ch <= 'X') {
            saw_body_token = true;
            has_multistate = true;
            uint8_t st = static_cast<uint8_t>((ch - 'A') + 1);
            for (int k = 0; k < count; ++k) {
                pat.cells.emplace_back(x, y);
                states.push_back(st);
                if (x > max_x) max_x = x;
                if (y > max_y) max_y = y;
                ++x;
            }
        } else if (ch >= 'p' && ch <= 'y') {
            saw_body_token = true;
            has_multistate = true;
            int val = (ch - 'p') + 1;
            while (i + 1 < body.size() && body[i + 1] >= 'p' && body[i + 1] <= 'y') {
                ++i;
                val = val * 10 + (body[i] - 'p') + 1;
            }
            if (i + 1 < body.size() && body[i + 1] >= 'A' && body[i + 1] <= 'X') {
                ++i;
                int full_state = val * 24 + (body[i] - 'A') + 1;
                uint8_t st = static_cast<uint8_t>(std::min(full_state, 255));
                for (int k = 0; k < count; ++k) {
                    pat.cells.emplace_back(x, y);
                    states.push_back(st);
                    if (x > max_x) max_x = x;
                    if (y > max_y) max_y = y;
                    ++x;
                }
            } else {
                throw std::invalid_argument("Incomplete multistate token in RLE");
            }
        } else {
            throw std::invalid_argument(std::string("Unsupported RLE token '") + ch + "'");
        }
    }

    if (run > 0) {
        throw std::invalid_argument("Dangling run count in RLE");
    }
    if (!saw_body_token) {
        throw std::invalid_argument("Empty or comment-only RLE with no pattern data");
    }

    int body_w = (max_x >= 0) ? (max_x + 1) : 0;
    int body_h = (max_y >= 0) ? (max_y + 1) : 0;
    pat.width = std::max(header_w, body_w);
    pat.height = std::max(header_h, body_h);
    if (has_multistate) {
        pat.lh_states = std::move(states);
    }
    return pat;
}

std::string to_rle(const Pattern2D& pat, const std::string& rule) {
    if (pat.cells.empty()) {
        std::ostringstream oss;
        oss << "x = " << pat.width << ", y = " << pat.height << ", rule = " << rule << "\n!\n";
        return oss.str();
    }

    const bool multistate =
        (!pat.lh_states.empty() && pat.lh_states.size() == pat.cells.size());

    struct CellEntry {
        int y;
        int x;
        uint8_t state;
    };
    std::vector<CellEntry> sorted;
    sorted.reserve(pat.cells.size());

    int min_x = pat.cells[0].first;
    int min_y = pat.cells[0].second;
    int max_x = min_x;
    int max_y = min_y;
    for (size_t i = 0; i < pat.cells.size(); ++i) {
        int cx = pat.cells[i].first;
        int cy = pat.cells[i].second;
        uint8_t st = multistate ? pat.lh_states[i] : 1;
        if (st == 0) continue;
        min_x = std::min(min_x, cx);
        min_y = std::min(min_y, cy);
        max_x = std::max(max_x, cx);
        max_y = std::max(max_y, cy);
        sorted.push_back({cy, cx, st});
    }

    if (sorted.empty()) {
        std::ostringstream oss;
        oss << "x = " << pat.width << ", y = " << pat.height << ", rule = " << rule << "\n!\n";
        return oss.str();
    }

    const int shift_x = (min_x < 0) ? -min_x : 0;
    const int shift_y = (min_y < 0) ? -min_y : 0;
    for (auto& e : sorted) {
        e.x += shift_x;
        e.y += shift_y;
    }
    std::sort(sorted.begin(), sorted.end(), [](const CellEntry& a, const CellEntry& b) {
        return std::tie(a.y, a.x, a.state) < std::tie(b.y, b.x, b.state);
    });

    // Deduplicate identical (y, x) keeping last state
    std::vector<CellEntry> uniq;
    uniq.reserve(sorted.size());
    for (const auto& e : sorted) {
        if (!uniq.empty() && uniq.back().y == e.y && uniq.back().x == e.x) {
            uniq.back().state = e.state;
        } else {
            uniq.push_back(e);
        }
    }

    const int out_w = std::max(pat.width, max_x + shift_x + 1);
    const int out_h = std::max(pat.height, max_y + shift_y + 1);

    std::ostringstream oss;
    oss << "x = " << out_w << ", y = " << out_h << ", rule = " << rule << "\n";

    std::string line_buf;
    auto emit_token = [&](const std::string& tok) {
        if (line_buf.size() + tok.size() > 70) {
            oss << line_buf << "\n";
            line_buf.clear();
        }
        line_buf += tok;
    };
    auto emit_run = [&](int count, const std::string& sym) {
        if (count <= 0) return;
        if (count == 1) {
            emit_token(sym);
        } else {
            emit_token(std::to_string(count) + sym);
        }
    };

    int cur_y = 0;
    int cur_x = 0;
    uint8_t run_state = 0;
    int run_len = 0;

    auto flush_run = [&]() {
        if (run_len > 0) {
            std::string sym = multistate ? encode_multistate_token(run_state)
                                         : (run_state == 0 ? "b" : "o");
            emit_run(run_len, sym);
            run_len = 0;
        }
    };

    for (const auto& c : uniq) {
        if (c.y > cur_y) {
            flush_run();
            emit_run(c.y - cur_y, "$");
            cur_y = c.y;
            cur_x = 0;
        }
        if (c.x > cur_x) {
            if (run_len > 0 && run_state != 0) {
                flush_run();
            }
            if (run_len > 0 && run_state == 0) {
                run_len += (c.x - cur_x);
            } else {
                run_state = 0;
                run_len = (c.x - cur_x);
            }
            cur_x = c.x;
        }
        if (run_len > 0 && run_state == c.state) {
            ++run_len;
        } else {
            flush_run();
            run_state = c.state;
            run_len = 1;
        }
        ++cur_x;
    }
    flush_run();
    emit_token("!");
    if (!line_buf.empty()) {
        oss << line_buf << "\n";
    }
    return oss.str();
}

}  // namespace golx
