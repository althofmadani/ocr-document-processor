# Error Handling Improvement Plan

## Current State Analysis

### Backend (app.py)
- ✅ Basic exception handlers (400, 404, 413, 500)
- ✅ OCRException handler exists
- ✅ Task progress protection for completed/errored/stopped states
- ✅ Background thread error catching
- ✅ File upload validation

### Frontend (index.html)
- ✅ Progress polling (1-second intervals)
- ✅ Stop/Pause/Resume functionality
- ✅ Basic toast notifications
- ✅ Log entries for errors

## Issues Identified

### 1. Upload Failed Scenarios
- No error state preserved when upload fails
- No retry UI for failed uploads
- No clear error display after failed upload
- File input not reset on error

### 2. Processing Stopped Scenarios  
- Polling continues after stop request sent
- Stopped state doesn't show restart options
- No option to restart after stop
- UI doesn't update properly when stopped

### 3. Page Reload Scenarios
- `currentTaskId` is lost on page reload
- No session persistence for task state
- No way to reconnect to running task after reload
- Progress state completely lost

### 4. Error Handling Gaps
- No explicit error callback when progress polling fails
- No network error handling for AJAX requests
- Progress callback errors silently ignored
- Provider initialization failures show generic errors
- No detailed error display for failed pages

### 5. UI Feedback Issues
- No visual indication when page fails
- Progress bars don't reflect partial failures
- Status badge doesn't indicate error type
- No retry option for failed pages
- Error messages in logs but not visible in UI

## Implementation Plan

### Phase 1: Backend Improvements
1. Add session-based task persistence with expiration
2. Create `/task/<task_id>` endpoint to check existing tasks
3. Add error state preservation in task storage
4. Implement proper cleanup on task stop/error

### Phase 2: Frontend Error Handling
1. Add network error handling for all AJAX requests
2. Implement retry mechanism for failed operations
3. Add error recovery UI after upload failure
4. Show detailed error messages in UI

### Phase 3: Progress & State Management
1. Persist task ID to sessionStorage
2. Reconnect to running tasks on page reload
3. Show task status immediately on page load
4. Add visual indicators for failed pages

### Phase 4: User Experience Improvements
1. Add "Start Over" button after stop/error
2. Show specific error details in progress section
3. Add retry button for failed pages
4. Improve status badge with error type
5. Add progress recovery for partially completed tasks

## Files to Modify
- `app.py` - Add task reconnection endpoints, improve error handlers
- `templates/index.html` - Add error recovery UI, improve state management
- `exceptions.py` - Add new error types if needed

## Success Criteria
- All error states are visible in UI
- Users can recover from errors without losing context
- Page reload preserves task state
- Clear distinction between stop, error, and completion

