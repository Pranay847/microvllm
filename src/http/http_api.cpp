#include "microvllm/http_api.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace microvllm {

using nlohmann::json;

namespace {

// Serialize with invalid UTF-8 replaced by U+FFFD rather than throwing. Generated text
// is raw engine bytes: a max_tokens cut, a cancel, or a stop string can land partway
// through a multi-byte character, and json::dump() would otherwise throw type_error
// 316 -- turning a successful generation into a 500 or a broken SSE stream.
std::string dump(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

// json::get<std::uint32_t>() is a static_cast, so 4294967296 would silently become 0.
bool fits_u32(const json& v) {
    return v.get<std::uint64_t>() <= std::numeric_limits<std::uint32_t>::max();
}

bool fits_i32(const json& v) {
    if (v.is_number_unsigned()) {
        return v.get<std::uint64_t>() <=
               static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    }
    return v.get<std::int64_t>() >= std::numeric_limits<std::int32_t>::min();
}

}  // namespace

RequestSpec parse_generate_request(std::string_view body) {
    json j;
    try {
        j = json::parse(body);
    } catch (const json::parse_error& e) {
        throw BadRequest(std::string("invalid JSON: ") + e.what());
    }
    if (!j.is_object()) {
        throw BadRequest("request body must be a JSON object");
    }

    RequestSpec spec;

    // Required: prompt (string).
    const auto prompt = j.find("prompt");
    if (prompt == j.end() || !prompt->is_string()) {
        throw BadRequest("\"prompt\" is required and must be a string");
    }
    spec.prompt = prompt->get<std::string>();

    // Optional scalars. Wrong types are reported rather than silently coerced.
    if (auto it = j.find("max_tokens"); it != j.end()) {
        if (!it->is_number_unsigned() || !fits_u32(*it)) {
            throw BadRequest("\"max_tokens\" must be a non-negative 32-bit integer");
        }
        spec.max_tokens = it->get<std::uint32_t>();
    }
    if (auto it = j.find("temperature"); it != j.end()) {
        if (!it->is_number()) {
            throw BadRequest("\"temperature\" must be a number");
        }
        spec.sampling.temperature = it->get<float>();
    }
    if (auto it = j.find("top_p"); it != j.end()) {
        if (!it->is_number()) {
            throw BadRequest("\"top_p\" must be a number");
        }
        spec.sampling.top_p = it->get<float>();
    }
    if (auto it = j.find("top_k"); it != j.end()) {
        if (!it->is_number_integer() || !fits_i32(*it)) {
            throw BadRequest("\"top_k\" must be a 32-bit integer");
        }
        spec.sampling.top_k = it->get<std::int32_t>();
    }
    if (auto it = j.find("seed"); it != j.end()) {
        if (!it->is_number_unsigned() || !fits_u32(*it)) {
            throw BadRequest("\"seed\" must be a non-negative 32-bit integer");
        }
        spec.sampling.seed = it->get<std::uint32_t>();
    }

    // Optional stop: a single string or an array of strings.
    if (auto it = j.find("stop"); it != j.end()) {
        if (it->is_string()) {
            spec.stop.push_back(it->get<std::string>());
        } else if (it->is_array()) {
            for (const auto& elem : *it) {
                if (!elem.is_string()) {
                    throw BadRequest("\"stop\" array must contain only strings");
                }
                spec.stop.push_back(elem.get<std::string>());
            }
        } else {
            throw BadRequest("\"stop\" must be a string or an array of strings");
        }
    }

    return spec;
}

std::string make_generate_response(std::string_view text, FinishReason reason, const Usage& usage) {
    const json j = {
        {"text", text},
        {"finish_reason", to_string(reason)},
        {"usage",
         {
             {"prompt_tokens", usage.prompt_tokens},
             {"completion_tokens", usage.completion_tokens},
             {"total_tokens", usage.total_tokens()},
         }},
    };
    return dump(j);
}

std::string make_error_response(std::string_view message) {
    const json j = {{"error", message}};
    return dump(j);
}

std::string make_request_log(RequestId id, const GenResult& result) {
    // Rounded to 0.01 ms: sub-microsecond precision is noise on a request that takes
    // milliseconds, and full float precision makes the lines hard to scan.
    const auto round2 = [](double v) { return std::round(v * 100.0) / 100.0; };
    const auto& t     = result.timing;

    const json j = {
        {"event", "request_complete"},
        {"request_id", id},
        {"finish_reason", to_string(result.reason)},
        {"prompt_tokens", result.usage.prompt_tokens},
        {"completion_tokens", result.usage.completion_tokens},
        {"cached_prompt_tokens", result.usage.cached_prompt_tokens},
        {"queue_wait_ms", round2(t.queue_wait_ms())},
        {"ttft_ms", round2(t.ttft_ms())},
        {"tpot_ms", round2(t.tpot_ms(result.usage.completion_tokens))},
        {"total_ms", round2(t.total_ms())},
        {"output_tokens_per_sec", round2(t.output_tokens_per_sec(result.usage.completion_tokens))},
    };
    return dump(j);
}

std::string make_stream_delta(std::string_view delta) {
    const json j = {{"text", delta}};
    return dump(j);
}

std::string make_stream_done(FinishReason reason, const Usage& usage) {
    const json j = {
        {"finish_reason", to_string(reason)},
        {"usage",
         {
             {"prompt_tokens", usage.prompt_tokens},
             {"completion_tokens", usage.completion_tokens},
             {"total_tokens", usage.total_tokens()},
         }},
    };
    return dump(j);
}

}  // namespace microvllm
