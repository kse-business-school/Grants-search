// OpenRouter adapter: accepts the same request shape llm.js builds for the
// Anthropic Messages API and returns a response in the same shape, so the
// extraction, retry and rejection logic is shared by both providers.
const axios = require('axios');

const API_URL = 'https://openrouter.ai/api/v1/chat/completions';

// Error types that describe this particular input, not the account or model.
const REFUSAL_ERROR_TYPES = new Set(['content_policy_violation', 'refusal']);

class OpenRouterError extends Error {
  constructor(message, { status, metadata } = {}) {
    super(message);
    this.name = 'OpenRouterError';
    this.status = status;
    this.metadata = metadata;
    // No status means the request never got an HTTP response.
    this.retryable = status === undefined || status === 408 || status === 429 || status >= 500;
    // Bad key, no credits, no permission or unknown model: every further
    // request in this run would fail the same way.
    this.fatal = [401, 402, 403, 404].includes(status);
  }
}

function isModerationRefusal(error) {
  const metadata = error.metadata || {};
  return REFUSAL_ERROR_TYPES.has(metadata.error_type) || Boolean(metadata.flagged_input);
}

function toApiError(body, httpStatus) {
  const details = body?.error || {};
  const status = typeof details.code === 'number' ? details.code : httpStatus;
  const message = details.message || `HTTP ${httpStatus}`;
  return new OpenRouterError(`OpenRouter ${status}: ${message}`, { status, metadata: details.metadata });
}

function buildRequestBody({ model, max_tokens, system, messages, output_config }) {
  const body = {
    model,
    max_tokens,
    messages: [{ role: 'system', content: system }, ...messages],
    response_format: {
      type: 'json_schema',
      json_schema: { name: 'grant_verdict', strict: true, schema: output_config.format.schema }
    },
    // Only route to endpoints that honour every parameter above; others would
    // silently ignore the JSON schema.
    provider: { require_parameters: true }
  };
  if (output_config.effort) {
    body.reasoning = { effort: output_config.effort };
  }
  return body;
}

function toMessage(data) {
  const choice = data?.choices?.[0];
  // Upstream failures can arrive with HTTP 200.
  if (data?.error || choice?.error) {
    throw toApiError(data.error ? data : choice, 502);
  }
  if (!choice) {
    throw new OpenRouterError('OpenRouter: response has no choices', { status: 502 });
  }
  if (choice.finish_reason === 'error') {
    throw new OpenRouterError('OpenRouter: generation failed', { status: 502 });
  }
  if (choice.finish_reason === 'content_filter' || choice.message?.refusal) {
    return { stop_reason: 'refusal', content: [] };
  }

  const text = choice.message?.content;
  return {
    stop_reason: choice.finish_reason === 'length' ? 'max_tokens' : 'end_turn',
    content: text ? [{ type: 'text', text }] : []
  };
}

async function createMessage(params, { apiKey, timeout, post = axios.post }) {
  if (!apiKey) {
    throw new OpenRouterError('OPENROUTER_API_KEY is not set', { status: 401 });
  }

  try {
    const { data } = await post(API_URL, buildRequestBody(params), {
      headers: { Authorization: `Bearer ${apiKey}` },
      timeout
    });
    return toMessage(data);
  } catch (error) {
    // Axios errors carry the request, including the Authorization header, so
    // only the message, status and error metadata are passed on.
    let apiError = error;
    if (!(error instanceof OpenRouterError)) {
      apiError = error.response
        ? toApiError(error.response.data, error.response.status)
        : new OpenRouterError(`OpenRouter request failed: ${error.message}`);
    }

    if (isModerationRefusal(apiError)) {
      return { stop_reason: 'refusal', content: [] };
    }
    throw apiError;
  }
}

module.exports = {
  createMessage,
  OpenRouterError,
  API_URL
};
