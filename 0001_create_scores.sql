CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    mode TEXT,
    score INTEGER,
    domain TEXT DEFAULT 'objects',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
