const test = require('node:test');
const assert = require('node:assert/strict');
// Set before llm.js loads .env, which never overrides existing variables.
process.env.LLM_PROVIDER = 'openrouter';
process.env.OPENROUTER_API_KEY = 'sk-or-test';
process.env.OPENROUTER_MODEL = '';
process.env.OPENROUTER_REASONING_EFFORT = 'low';
const axios = require('axios');

// llm.js reaches OpenRouter through createMessage's default `post`, which is
// bound at call time, so replacing axios.post intercepts every request.
const realPost = axios.post;
let respond;
let requests = [];
axios.post = async (url, body, options) => {
  requests.push({ url, body, options });
  return respond();
};
test.after(() => { axios.post = realPost; });

const { extractGrantInfo, isLlmUnavailable, resetLlmAvailability, CONFIG } = require('../src/services/llm');

const sourceText = 'Достатньо довгий текст можливості для перевірки структурованого витягання даних. '.repeat(2);
const verdict = {
  title: 'Навчання менеджменту',
  deadline: '31-12-2026',
  category: 'Освіта',
  type: 'grant',
  low_budget: false,
  rejection_reason: null
};

const completion = (overrides = {}) => () => ({
  data: {
    choices: [{ finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(verdict) }, ...overrides }]
  }
});

const httpError = (status, message, metadata) => () => {
  const error = new Error(`Request failed with status code ${status}`);
  error.response = { status, data: { error: { code: status, message, metadata } } };
  throw error;
};

async function run(responder) {
  resetLlmAvailability();
  requests = [];
  respond = responder;
  const rejections = [];
  const result = await extractGrantInfo(sourceText, 'https://example.test/grant', {
    today: new Date(2026, 9, 12),
    saveRejectedGrant: async (...args) => rejections.push(args),
    sleep: async () => {}
  });
  return { result, rejections };
}

test('OpenRouter request carries the model, schema, effort and key', async () => {
  const { result } = await run(completion());

  assert.equal(CONFIG.PROVIDER, 'openrouter');
  assert.equal(result.category, 'Освіта');
  const [{ url, body, options }] = requests;
  assert.equal(url, 'https://openrouter.ai/api/v1/chat/completions');
  assert.equal(options.headers.Authorization, 'Bearer sk-or-test');
  assert.equal(options.timeout, CONFIG.REQUEST_TIMEOUT);
  assert.equal(body.model, 'anthropic/claude-haiku-5.5');
  assert.deepEqual(body.messages.map(message => message.role), ['system', 'user']);
  assert.equal(body.response_format.type, 'json_schema');
  assert.equal(body.response_format.json_schema.strict, true);
  assert.equal(body.response_format.json_schema.schema.additionalProperties, false);
  assert.deepEqual(body.reasoning, { effort: 'low' });
  assert.deepEqual(body.provider, { require_parameters: true });
});

test('bad key, no credits, forbidden and unknown model stop the run without blacklisting', async () => {
  for (const status of [401, 402, 403, 404]) {
    const { result, rejections } = await run(httpError(status, 'nope'));
    assert.equal(result, null);
    assert.equal(requests.length, 1, `status ${status}`);
    assert.equal(isLlmUnavailable(), true, `status ${status}`);
    assert.equal(rejections.length, 0);
  }
});

test('transient failures are retried, including errors sent with HTTP 200', async () => {
  const responders = [
    httpError(429, 'rate limited'),
    httpError(502, 'bad gateway'),
    () => { throw new Error('timeout of 60000ms exceeded'); },
    () => ({ data: { error: { code: 502, message: 'provider failed' } } }),
    completion({ finish_reason: 'error' })
  ];
  for (const responder of responders) {
    const { result, rejections } = await run(responder);
    assert.equal(result, null);
    assert.equal(requests.length, CONFIG.RETRY_COUNT);
    assert.equal(isLlmUnavailable(), false);
    assert.equal(rejections.length, 0);
  }
});

test('a malformed request is not retried', async () => {
  await run(httpError(400, 'bad request'));
  assert.equal(requests.length, 1);
  assert.equal(isLlmUnavailable(), false);
});

test('refusals and moderation blocks skip only that opportunity', async () => {
  const responders = [
    completion({ finish_reason: 'content_filter' }),
    completion({ message: { role: 'assistant', content: null, refusal: 'no' } }),
    httpError(403, 'flagged', { reasons: ['violence'], flagged_input: 'text' }),
    () => ({ data: { error: { code: 403, message: 'flagged', metadata: { flagged_input: 'text' } } } })
  ];
  for (const responder of responders) {
    const { result, rejections } = await run(responder);
    assert.equal(result, null);
    assert.equal(requests.length, 1);
    assert.equal(isLlmUnavailable(), false);
    assert.equal(rejections.length, 0);
  }
});
