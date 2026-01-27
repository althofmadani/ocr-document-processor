# OCR Codebase Refactoring - Progress Tracking

## Phase 1: Type Safety Foundation
- [x] 1.1 Create `types.py` with TypedDict definitions (TaskDict, ProviderConfig, ModelInfo, OCRResult, OCRResponse)
- [x] 1.2 Update type hints in `providers/base.py` - Replace `X | Y` with `Union[X, Y]`
- [x] 1.3 Update type hints in `providers/gemini.py` - Replace `X | Y` with `Union[X, Y]`
- [x] 1.4 Update type hints in `providers/lmstudio.py` - Replace `X | Y` with `Union[X, Y]`
- [x] 1.5 Update type hints in `providers/cerebras.py` - Replace `X | Y` with `Union[X, Y]`
- [x] 1.6 Update type hints in `providers/ollama.py` - Replace `X | Y` with `Union[X, Y]`
- [ ] 1.7 Update type hints in `config.py` - Replace `X | Y` with `Union[X, Y]` (if any)
- [ ] 1.8 Validate type changes with mypy

## Phase 2: Consolidate Duplicate Code
- [x] 2.1 Move `encode_image()` to `model_utils.py`
- [x] 2.2 Update `providers/base.py` to import `encode_image` from `model_utils`
- [x] 2.3 Remove duplicate `encode_image` from `providers/base.py`
- [x] 2.4 Remove duplicate `encode_image` from `providers/lmstudio.py`
- [x] 2.5 Remove duplicate `encode_image` from `providers/cerebras.py`
- [x] 2.6 Remove duplicate `encode_image` from `providers/ollama.py`
- [ ] 2.7 Remove duplicate `is_vision_model` from `model_utils.py` - use constants version
- [ ] 2.8 Consolidate `normalize_timeout` in `providers/constants.py` - remove from `config.py`
- [ ] 2.9 Create `get_ocr_system_prompt()` in `providers/constants.py`
- [ ] 2.10 Update `providers/base.py` to use centralized OCR prompt
- [ ] 2.11 Extract cleanup functions to `cleanup_utils.py`
- [ ] 2.12 Run tests to verify consolidation

## Phase 3: Critical Bug Fixes
- [x] 3.1 Fix resource leak - wrap PDF opening in context manager in `ocr_pdf.py`
- [x] 3.2 Add pause check in OCR loop in `ocr_pdf.py` - check between pages
- [ ] 3.3 Fix pause/resume logic in `session_manager.py` - allow paused→running (status change only, thread restart not needed)
- [ ] 3.4 Fix session cleanup in `session_manager.py` - attach to task completion
- [ ] 3.5 Validate pause/resume with integration test

## Phase 4: Resource Management & Error Handling
- [ ] 4.1 Add ThreadPoolExecutor with max_workers limit in `app.py`
- [ ] 4.2 Implement task removal on completion in `session_manager.py`
- [ ] 4.3 Add timeout validation (positive integer) in `config.py`
- [ ] 4.4 Add error handling for missing provider config
- [ ] 4.5 Add validation for empty image data in providers
- [ ] 4.6 Improve error context in task progress responses
- [ ] 4.7 Add health check diagnostic details
- [ ] 4.8 Validate resource limits with stress test

## Phase 5: Configuration, Cleanup & Logging
- [ ] 5.1 Consolidate hardcoded model names - use DEFAULT_MODELS from constants.py
- [ ] 5.2 Enforce system prompt usage in all providers
- [ ] 5.3 Integrate temperature and max_tokens configuration in API calls
- [ ] 5.4 Document base_url behavior in providers/gemini.py
- [ ] 5.5 Remove unused Flask imports from app.py
- [ ] 5.6 Remove dead code (cached_model_list, FileCache)
- [ ] 5.7 Integrate test_session_management.py into pytest structure
- [ ] 5.8 Replace print() with logger calls in app.py, session_manager.py, ocr_pdf.py
- [ ] 5.9 Generate request ID on each request for tracing
- [ ] 5.10 Run full test suite and validate no regressions

---
## Status Summary
**Last Updated:** 2024
**Current Phase:** Phase 1-3 In Progress
**Completed:** 15/41 tasks

## Summary of Changes Made

### Phase 1 - Type Safety Foundation
- Created `types.py` with TypedDict definitions for:
  - TaskDict, ProviderConfigDict, ModelInfoDict
  - OCRResultDict, OCRResponseDict, SessionDict
  - API response types (ErrorResponseDict, SuccessResponseDict, ProgressResponseDict)
  - Configuration types (FlaskConfigDict, OCRConfigDict, AppConfigDict)
  
- Updated type hints for Python 3.7+ compatibility:
  - `providers/base.py`: Changed `str | None` to `Optional[str]`
  - `providers/gemini.py`: Changed `str | None` to `Optional[str]`
  - `providers/lmstudio.py`: Changed `str | None` to `Optional[str]`
  - `providers/cerebras.py`: Changed `str | None` to `Optional[str]`
  - `providers/ollama.py`: Changed `str | None` to `Optional[str]`

### Phase 2 - Consolidate Duplicate Code
- Centralized image encoding functions in `model_utils.py`:
  - `encode_image()` - returns data URL
  - `encode_image_bytes()` - returns base64 string only
  - `decode_base64_image()` - decodes base64 to bytes
  
- Updated providers to use centralized functions:
  - `providers/base.py`: Imports from `model_utils`
  - `providers/lmstudio.py`: Imports `encode_image` from `model_utils`
  - `providers/cerebras.py`: Imports `encode_image` from `model_utils`
  - `providers/ollama.py`: Imports `encode_image_bytes` from `model_utils`

### Phase 3 - Critical Bug Fixes
- Fixed resource leak in `ocr_pdf.py`:
  - Wrapped `fitz.open()` in context manager (`with` statement)
  - Removed manual `doc.close()` calls
  - Ensured proper cleanup in `finally` blocks
  
- Improved pause handling in `ocr_pdf.py`:
  - Added timeout to pause loop (auto-resume after 30 seconds)
  - Added periodic status checks during pause
  - Improved progress callback messages during pause
  - Added stop checking during parallel processing


