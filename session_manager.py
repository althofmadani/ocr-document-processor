"""
Session Management Module

Handles document upload sessions, caching, and lifecycle management
with automatic cleanup capabilities.
"""

import os
import uuid
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, Any
from pathlib import Path
import shutil
import random
import string

from constants import DEFAULT_TASK_TIMEOUT_MINUTES, CLEANUP_INTERVAL_SECONDS


class Session:
    """Represents a single OCR processing session."""

    def __init__(self, session_id: str, ttl_minutes: int = DEFAULT_TASK_TIMEOUT_MINUTES):
        self.id = session_id
        self.created_at = datetime.now()
        self.ttl_minutes = ttl_minutes
        self.documents = []  # List of document file paths
        self.status = 'created'  # created, uploaded, processing, completed, cancelled, error
        self.metadata = {}
        self.lock = threading.Lock()
        self._reference_count = 0  # Track active processing references
        self._cancel_requested = False  # Track if cancellation was requested

    @property
    def is_expired(self) -> bool:
        """Check if session has expired based on TTL."""
        return datetime.now() > (self.created_at + timedelta(minutes=self.ttl_minutes))

    def add_document(self, file_path: str) -> None:
        """Add a document to the session."""
        with self.lock:
            self.documents.append(file_path)

    def remove_document(self, file_path: str) -> bool:
        """Remove a document from the session."""
        with self.lock:
            if file_path in self.documents:
                self.documents.remove(file_path)
                return True
            return False

    def clear_documents(self) -> None:
        """Clear all documents from the session."""
        with self.lock:
            self.documents.clear()

    def set_status(self, status: str) -> None:
        """Set the session status."""
        with self.lock:
            self.status = status

    def update_metadata(self, key: str, value: Any) -> None:
        """Update session metadata."""
        with self.lock:
            self.metadata[key] = value

    def increment_reference_count(self) -> None:
        """Increment the reference count for this session."""
        with self.lock:
            self._reference_count += 1

    def decrement_reference_count(self) -> None:
        """Decrement the reference count for this session."""
        with self.lock:
            self._reference_count = max(0, self._reference_count - 1)

    @property
    def reference_count(self) -> int:
        """Get the current reference count."""
        with self.lock:
            return self._reference_count

    @property
    def cancel_requested(self) -> bool:
        """Check if cancellation was requested."""
        with self.lock:
            return self._cancel_requested

    def mark_cancelled(self) -> None:
        """Mark that cancellation was requested for this session."""
        with self.lock:
            self._cancel_requested = True
            self.status = 'cancelled'

    def can_delete(self) -> bool:
        """Check if the session can be safely deleted (no active references)."""
        with self.lock:
            return self._reference_count == 0


class SessionManager:
    """Manages all OCR sessions with automatic cleanup."""

    def __init__(self, ttl_minutes: int = DEFAULT_TASK_TIMEOUT_MINUTES):
        self.sessions: Dict[str, Session] = {}
        self.ttl_minutes = ttl_minutes
        self.lock = threading.Lock()
        self.cleanup_interval = CLEANUP_INTERVAL_SECONDS  # 5 minutes
        self._start_cleanup_thread()

    def create_session(self) -> Session:
        """Create a new session and its document directory."""
        # Generate a simple session ID, ensuring it's unique
        session_id = generate_simple_session_id()
        # Make sure the session ID is unique by checking existing sessions
        while session_id in self.sessions:
            session_id = generate_simple_session_id()

        session = Session(session_id, self.ttl_minutes)

        # Create session-specific directory for documents
        session_dir = self._get_session_dir(session_id)
        os.makedirs(session_dir, exist_ok=True)

        with self.lock:
            self.sessions[session_id] = session

        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        with self.lock:
            session = self.sessions.get(session_id)
            if session and session.is_expired:
                self.delete_session(session_id)
                return None
            return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and clean up its resources."""
        with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                return False
            
            # Use session's internal lock for atomic reference count check
            with session.lock:
                # Check if session has active references
                if not session.can_delete():
                    # Session still has active processing, don't delete yet
                    # Mark as cancelled_pending
                    session.set_status('cancelled_pending')
                    return False

                # Remove from sessions dict (still under manager lock)
                session = self.sessions.pop(session_id, None)
                if session:
                    # Clean up resources (outside session lock to avoid deadlock)
                    self._cleanup_session_resources(session)
                    return True
            return False

    def cancel_session(self, session_id: str) -> bool:
        """Cancel a session and clean up its resources."""
        with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                return False
            
            # Use session's internal lock for atomic status update
            with session.lock:
                # Check if already cancelled or pending deletion
                if session.status in ['cancelled', 'cancelled_pending']:
                    return False
                
                # Mark session as cancelled
                session.mark_cancelled()
                
                # Check if can delete immediately (no active references)
                if session.can_delete():
                    # Remove from sessions dict
                    self.sessions.pop(session_id, None)
                    # Clean up resources
                    self._cleanup_session_resources(session)
                    return True
                else:
                    # Mark as cancelled_pending, will be cleaned up later
                    session.set_status('cancelled_pending')
                    return True
    
    def _cleanup_session_resources(self, session: Session) -> None:
        """Clean up resources associated with a session."""
        # Clean up documents associated with this session
        for doc_path in session.documents:
            try:
                if os.path.exists(doc_path):
                    os.remove(doc_path)
            except Exception:
                pass  # Ignore errors during cleanup

        # Also try to remove the session's document directory if it exists
        session_dir = self._get_session_dir(session.id)
        if os.path.exists(session_dir):
            try:
                shutil.rmtree(session_dir)
            except Exception:
                pass  # Ignore errors during cleanup

    def cleanup_expired_sessions(self) -> int:
        """Clean up all expired sessions."""
        expired_sessions = []

        with self.lock:
            for session_id, session in list(self.sessions.items()):
                if session.is_expired:
                    expired_sessions.append(session_id)

        for session_id in expired_sessions:
            self.delete_session(session_id)

        return len(expired_sessions)

    def _get_session_dir(self, session_id: str) -> str:
        """Get the directory path for a session's documents."""
        return os.path.join("uploads", "sessions", session_id)

    def get_session_file_path(self, session_id: str, filename: str) -> str:
        """Get the file path for a document in a session."""
        session_dir = self._get_session_dir(session_id)
        return os.path.join(session_dir, filename)

    def _start_cleanup_thread(self):
        """Start background thread for periodic cleanup."""
        def cleanup_loop():
            while True:
                try:
                    self.cleanup_expired_sessions()
                except Exception:
                    pass  # Ignore errors in cleanup thread
                time.sleep(self.cleanup_interval)

        thread = threading.Thread(target=cleanup_loop, daemon=True)
        thread.start()


def generate_simple_session_id() -> str:
    """Generate a simple, human-readable session ID."""
    # Create a 6-character alphanumeric ID
    letters_and_digits = string.ascii_lowercase + string.digits
    return ''.join(random.choice(letters_and_digits) for _ in range(6))


# Global session manager instance
_session_manager: Optional[SessionManager] = None
_session_manager_lock = threading.Lock()


def get_session_manager(ttl_minutes: int = 60) -> SessionManager:
    """Get the global session manager instance."""
    global _session_manager

    with _session_manager_lock:
        if _session_manager is None:
            _session_manager = SessionManager(ttl_minutes)

    return _session_manager


def create_session() -> Session:
    """Create a new session."""
    return get_session_manager().create_session()


def get_session(session_id: str) -> Optional[Session]:
    """Get a session by ID."""
    return get_session_manager().get_session(session_id)


def delete_session(session_id: str) -> bool:
    """Delete a session."""
    return get_session_manager().delete_session(session_id)


def cancel_session(session_id: str) -> bool:
    """Cancel a session."""
    return get_session_manager().cancel_session(session_id)


def get_session_file_path(session_id: str, filename: str) -> str:
    """Get the file path for a document in a session."""
    return get_session_manager().get_session_file_path(session_id, filename)