# Plan: Fix Model Selection Dropdown UI Issue

## Issue Summary
The configuration panel UI dropdown is not working - when the user selects a different provider and places the API key, the model selection doesn't show models from the selected provider.

## Status: ✅ COMPLETED

## Root Causes Identified

### 1. Provider Change Handler Issue
The `providerSelect.change()` handler called `loadModels()` but the dropdown options were not being properly updated. The dropdown trigger text showed "Loading models..." but the options were not populated.

### 2. Custom Dropdown Event Handler Conflict
The custom model dropdown (`#customModelSelectTrigger`) had a click handler that called `loadModels()`, but there was no proper check to see if models were already loaded for the current provider.

### 3. Model Loading Synchronization
When provider changed, the API endpoint and API key were updated but the model loading was not properly triggered with the new configuration.

## Files Edited

1. **templates/index.html** - Fixed the provider change handler, model dropdown click handler, and ensured models are loaded properly

## Specific Fixes Implemented

### Fix 1: Updated Provider Change Handler ✅
- Clear existing model selection when provider changes
- Show loading state with spinner
- Load models with the new provider's configuration using the new `loadModelsWithConfig` function

### Fix 2: Created Enhanced loadModelsWithConfig Function ✅
- New function accepts provider, baseUrl, apiKey, and timeout parameters
- Proper error handling with user-friendly messages
- Debug logging to track model loading process
- Stores which provider the models were loaded for

### Fix 3: Improved Custom Dropdown Click Handler ✅
- Checks if models are already loaded for current provider
- Loads models if needed before showing dropdown
- Shows loading spinner during model fetch

### Fix 4: Updated All Event Handlers ✅
- Refresh models button now uses `loadModelsWithConfig`
- API key blur/enter handlers now use `loadModelsWithConfig`
- API endpoint blur/enter handlers now use `loadModelsWithConfig`
- Save config handler now uses `loadModelsWithConfig`

### Fix 5: Added Debug Logging ✅
- Console log statements added at key points:
  - Provider change
  - API key/endpoint changes
  - Model loading start/finish/errors
  - Dropdown click events

## Testing Steps
1. Start the Flask application
2. Open the web UI at http://localhost:8080
3. Select different providers and verify models load correctly
4. Enter API keys for cloud providers and verify models load
5. Use the refresh button to reload models
6. Check browser console for debug logs

## Expected Behavior After Fix
1. When provider changes, models for that provider are fetched automatically
2. When API key is entered and focus leaves the field, models are reloaded
3. When the dropdown is clicked, models are shown (loading if not yet fetched)
4. Error messages are displayed if model loading fails
5. Debug logs are visible in the browser console

