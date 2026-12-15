# AICostManager Documentation

To use the SDK you must create a free account at [AICostManager](https://aicostmanager.com)
and generate an API key. Set it in the `AICM_API_KEY` environment variable or
pass it directly to the client or tracker.

## User Guides

- [Usage](usage.md) - Basic SDK usage and API examples
- [Tracker](tracker.md) - Record custom usage events
- [Batch Tracking](batch_tracking.md) - Efficiently track multiple events at once
- [LLM Wrappers](llm_wrappers.md) - Drop-in clients that track usage automatically
- [Configuration](config.md) - Settings and defaults
- [Limit Managers](limit_managers.md) - Manage usage limits and triggered limits
- [Django](django.md) - Integrate with Django projects
- [FastAPI](fastapi.md) - Integrate with FastAPI applications
- [Streamlit](streamlit.md) - Track usage from Streamlit apps
- [Background Delivery](background_delivery.md) - Non-blocking, batched in-memory delivery
- [Persistent Delivery](persistent_delivery.md) - Durable SQLite-backed delivery queue
- [Persistent Queue Manager](persistent_queue_manager.md) - Inspect or repair persistent queues
- [Querying Costs](costs_query.md) - Query tracked cost data
- [HeyGen](heygen.md) - HeyGen streaming session tracking
- [Deepgram](deepgram.md) - Deepgram transcription and TTS tracking
- [Gemini](gemini.md) - Gemini usage tracking

## Development

- [Testing](testing.md) - Running tests and validation
- [Build & Deploy](build_and_deploy.md) - Release process and deployment

## Reference

- [Changelog](../CHANGELOG.md) - Version history and changes
- [Live OpenAPI schema](/api/v1/openapi.json) - Generated API specification
