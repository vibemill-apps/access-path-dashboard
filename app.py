import os
import sqlite3
from flask import Flask, render_template, request, jsonify, session
from helpers import build_tfidf_vectors, cosine_similarity, preprocess_text

app = Flask(__name__)
app.secret_key = os.urandom(24)

DATABASE = 'accesspath.db'

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT,
            tags TEXT,
            accessibility_features TEXT,
            score REAL DEFAULT 0.0,
            num_ratings INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            item_id INTEGER,
            vote INTEGER, -- 1 for up, -1 for down
            UNIQUE(session_id, item_id)
        );
    ''')
    # Seed data if empty
    cur = conn.execute('SELECT COUNT(*) FROM items')
    if cur.fetchone()[0] == 0:
        items = [
            ('Library Quiet Zone', 'A silent study area with individual carrels and dim lighting.', 'quiet,study,library', 'quiet_zone,good_lighting,seating', 4.2, 10),
            ('Student Union Ramp Access', 'Main entrance with ramp, automatic doors, and accessible bathrooms nearby.', 'entrance,ramp,accessible', 'wheelchair_ramp,accessible_bathroom,automatic_doors', 3.8, 8),
            ('Science Building Elevator Route', 'Elevator route from ground floor to labs, with tactile indicators.', 'elevator,route,lab', 'elevator,tactile,wide_hallways', 4.0, 12),
            ('Dining Hall - Low Noise', 'Dining hall with designated quiet seating area and adjustable lighting.', 'dining,quiet,lighting', 'quiet_zone,adjustable_lighting,seating', 3.5, 6),
            ('Outdoor Pathway with Benches', 'Paved path with rest benches, shade, and curb cuts.', 'outdoor,path,benches', 'wheelchair_ramp,seating,curb_cuts', 4.5, 15),
            ('Accessible Computer Lab', 'Lab with height-adjustable desks, screen readers, and voice input.', 'computer,lab,assistive', 'height_adjustable,screen_reader,voice_input', 4.8, 20),
        ]
        conn.executemany('INSERT INTO items (name, description, tags, accessibility_features, score, num_ratings) VALUES (?,?,?,?,?,?)', items)
        conn.commit()
    conn.close()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    selected_needs = request.form.getlist('needs')
    text_input = request.form.get('text_input', '').strip()
    
    # Build user query string
    query = ' '.join(selected_needs) + ' ' + text_input
    if not query.strip():
        return jsonify({'error': 'Please select at least one need or enter a description.'}), 400
    
    conn = get_db()
    items = conn.execute('SELECT * FROM items').fetchall()
    conn.close()
    
    if not items:
        return jsonify({'recommendations': []})
    
    # Prepare item texts for TF-IDF
    item_texts = []
    for item in items:
        # Combine tags, features, and description
        text = f"{item['tags']} {item['accessibility_features']} {item['description']}"
        item_texts.append(text)
    
    # Build TF-IDF vectors
    all_texts = [query] + item_texts
    tfidf_matrix = build_tfidf_vectors(all_texts)
    query_vec = tfidf_matrix[0]
    item_vectors = tfidf_matrix[1:]
    
    # Compute similarities
    similarities = []
    for i, item_vec in enumerate(item_vectors):
        sim = cosine_similarity(query_vec, item_vec)
        # Boost by item score (average rating) if available
        score = items[i]['score']
        # Normalize score to 0-1 (assuming max 5)
        score_norm = min(score / 5.0, 1.0)
        combined = 0.7 * sim + 0.3 * score_norm
        similarities.append((combined, items[i]))
    
    # Sort descending
    similarities.sort(key=lambda x: x[0], reverse=True)
    top = similarities[:5]
    
    results = []
    for score, item in top:
        # Generate explanation
        matching_features = []
        for need in selected_needs:
            if need in item['accessibility_features']:
                matching_features.append(need.replace('_', ' ').title())
        if not matching_features:
            # Fall back to tags
            matching_features = [t.strip().title() for t in item['tags'].split(',') if t.strip() in query]
        explanation = f"You might like **{item['name']}** because it offers {', '.join(matching_features[:3])} and is rated {item['score']:.1f}/5 by peers."
        results.append({
            'id': item['id'],
            'name': item['name'],
            'description': item['description'],
            'score': round(score, 3),
            'explanation': explanation
        })
    
    return jsonify({'recommendations': results})

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    item_id = data.get('item_id')
    vote = data.get('vote')  # 1 for up, -1 for down
    if not item_id or vote not in (1, -1):
        return jsonify({'error': 'Invalid feedback'}), 400
    
    # Use session ID for unique voting
    if 'user_id' not in session:
        session['user_id'] = os.urandom(8).hex()
    user_id = session['user_id']
    
    conn = get_db()
    try:
        conn.execute('INSERT INTO feedback (session_id, item_id, vote) VALUES (?,?,?)',
                     (user_id, item_id, vote))
        conn.commit()
        # Update item score
        cur = conn.execute('SELECT AVG(vote) as avg_vote FROM feedback WHERE item_id=?', (item_id,))
        avg = cur.fetchone()['avg_vote']
        # Convert avg vote (-1 to 1) to score 0-5
        new_score = (avg + 1) * 2.5
        conn.execute('UPDATE items SET score=?, num_ratings=num_ratings+1 WHERE id=?', (new_score, item_id))
        conn.commit()
        return jsonify({'success': True, 'new_score': round(new_score, 1)})
    except sqlite3.IntegrityError:
        return jsonify({'error': 'You have already voted on this item.'}), 400
    finally:
        conn.close()

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
# fix later
# recheck this
