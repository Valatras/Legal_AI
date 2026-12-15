CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT NOT NULL, handle TEXT NOT NULL UNIQUE,
    salt BLOB NOT NULL, key BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user_id INTEGER REFERENCES users ON DELETE CASCADE,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
    title TEXT NOT NULL, updated REAL, pending INTEGER DEFAULT 0,
    summary TEXT DEFAULT '', offset INTEGER DEFAULT 0, strategy TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL REFERENCES chats ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_messages ON messages(chat_id);
CREATE INDEX IF NOT EXISTS user_chats ON chats(user_id,updated);

-- Les anciennes réponses restent lisibles sans trace associée.
CREATE TABLE IF NOT EXISTS response_traces (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    route TEXT NOT NULL,
    steps TEXT NOT NULL
);
