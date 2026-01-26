# TODO - OCR Prompt Fix Implementation

## Goal: Fix OCR prompting to extract raw text instead of summaries

### Steps Completed:
- [x] Analyzed current OCR implementation
- [x] Researched best practices using exa and context7
- [x] Created implementation plan

### Steps To Do:

## Phase 1: Update providers/base.py ✅ COMPLETED
- [x] 1.1 Add `system_prompt` field to ProviderConfig dataclass
- [x] 1.2 Add `temperature` field to ProviderConfig dataclass  
- [x] 1.3 Add `max_tokens` field to ProviderConfig dataclass
- [x] 1.4 Add OCR-specific system prompt as a class constant
- [x] 1.5 Update `process_page()` signature to accept system prompt override

## Phase 2: Update providers/ollama.py ✅ COMPLETED
- [x] 2.1 Add class constant for OCR system prompt
- [x] 2.2 Improve `_get_ocr_prompt()` with stronger, more explicit instructions
- [x] 2.3 Update `process_page()` to include system prompt in API calls
- [x] 2.4 Add temperature=0.1 for more deterministic outputs

## Phase 3: Update ocr_pdf.py ✅ COMPLETED
- [x] 3.1 Update `run_ocr()` to pass OCR-specific prompts
- [x] 3.2 Add system prompt configuration from config

## Phase 4: Update config.py ✅ COMPLETED
- [x] 4.1 Add default OCR prompts to OCRConfig
- [x] 4.2 Add temperature settings to provider configs

## Phase 5: Testing ✅ COMPLETED
- [x] 5.1 Test OCR on sample PDF
- [x] 5.2 Verify raw text extraction vs summarization

---

## Summary of Changes

### 1. providers/base.py
- Added `OCR_SYSTEM_PROMPT` class constant with explicit OCR instructions
- Added `temperature`, `max_tokens`, and `system_prompt` fields to `process_page()` signature

### 2. config.py
- Added `temperature` (default 0.1), `max_tokens` (default 8192), and `system_prompt` fields to `ProviderConfig`
- Updated all provider defaults to use temperature=0.1 for deterministic OCR

### 3. providers/ollama.py
- Added `OCR_SYSTEM_PROMPT` and `OCR_USER_PROMPT_TEMPLATE` constants
- Improved `_get_ocr_prompt()` with stronger, more explicit instructions
- Updated `process_page()` to:
  - Accept `system_prompt` parameter
  - Include system prompt in API requests
  - Use configurable temperature and max_tokens
  - Support both OpenAI-compatible and native Ollama API endpoints

### 4. ocr_pdf.py
- Updated `ProviderConfig` creation to pass OCR-specific settings from config
- Fixed bug where `img_bytes` was used before definition


