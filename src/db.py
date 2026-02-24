import sqlite3
from datetime import datetime

conn = sqlite3.connect('../capstone.db')
c = conn.cursor()

c.execute('''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
)
''')

c.execute('''
CREATE TABLE IF NOT EXISTS user_conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    conversation_id TEXT NOT NULL,
    message_type TEXT NOT NULL,
    content TEXT NOT NULL
)
''')

conn.commit()
conn.close()

print("Database and table created (or already exists).")