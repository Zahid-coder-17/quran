import express from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
import axios from 'axios';

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3001;

app.use(cors());
app.use(express.json());

// Robust JSON Cleaning Utility
const cleanJSON = (str) => {
  try {
    const cleaned = str.replace(/```json/g, '').replace(/```/g, '').trim();
    return JSON.parse(cleaned);
  } catch (e) {
    throw new Error(`Malformed JSON response: ${str}`);
  }
};

const SURAH_NAMES = {
  1: "Al-Fatihah", 2: "Al-Baqarah", 3: "Ali 'Imran", 4: "An-Nisa'", 5: "Al-Ma'idah",
  6: "Al-An'am", 7: "Al-A'raf", 8: "Al-Anfal", 9: "At-Tawbah", 10: "Yunus",
  11: "Hud", 12: "Yusuf", 13: "Ar-Ra'd", 14: "Ibrahim", 15: "Al-Hijr",
  16: "An-Nahl", 17: "Al-Isra'", 18: "Al-Kahf", 19: "Maryam", 20: "Ta-Ha",
  21: "Al-Anbiya'", 22: "Al-Hajj", 23: "Al-Mu'minun", 24: "An-Nur", 25: "Al-Furqan",
  26: "Ash-Shu'ara'", 27: "An-Naml", 28: "Al-Qasas", 29: "Al-'Ankabut", 30: "Ar-Rum",
  31: "Luqman", 32: "As-Sajdah", 33: "Al-Ahzab", 34: "Saba'", 35: "Fatir",
  36: "Ya-Sin", 37: "As-Saffat", 38: "Sad", 39: "Az-Zumar", 40: "Ghafir",
  41: "Fussilat", 42: "Ash-Shura", 43: "Az-Zukhruf", 44: "Ad-Dukhan", 45: "Al-Jathiyah",
  46: "Al-Ahqaf", 47: "Muhammad", 48: "Al-Fath", 49: "Al-Hujurat", 50: "Qaf",
  51: "Adh-Dhariyat", 52: "At-Tur", 53: "An-Najm", 54: "Al-Qamar", 55: "Ar-Rahman",
  56: "Al-Waqi'ah", 57: "Al-Hadid", 58: "Al-Mujadilah", 59: "Al-Hashr", 60: "Al-Mumtahanah",
  61: "As-Saff", 62: "Al-Jumu'ah", 63: "Al-Munafiqun", 64: "At-Taghabun", 65: "At-Talaq",
  66: "At-Tahrim", 67: "Al-Mulk", 68: "Al-Qalam", 69: "Al-Haqqah", 70: "Al-Ma'arij",
  71: "Nuh", 72: "Al-Jinn", 73: "Al-Muzzammil", 74: "Al-Muddaththir", 75: "Al-Qiyamah",
  76: "Al-Insan", 77: "Al-Mursalat", 78: "An-Naba'", 79: "An-Nazi'at", 80: "Abasa",
  81: "At-Takwir", 82: "Al-Infitar", 83: "Al-Mutaffifin", 84: "Al-Inshiqaq", 85: "Al-Buruj",
  86: "At-Tariq", 87: "Al-A'la", 88: "Al-Ghashiyah", 89: "Al-Fajr", 90: "Al-Balad",
  91: "Ash-Shams", 92: "Al-Layl", 93: "Ad-Duha", 94: "Ash-Sharh", 95: "At-Tin",
  96: "Al-'Alaq", 97: "Al-Qadr", 98: "Al-Bayyinah", 99: "Az-Zalzalah", 100: "Al-'Adiyat",
  101: "Al-Qari'ah", 102: "At-Takathur", 103: "Al-'Asr", 104: "Al-Humazah", 105: "Al-Fil",
  106: "Quraysh", 107: "Al-Ma'un", 108: "Al-Kawthar", 109: "Al-Kafirun", 110: "An-Nasr",
  111: "Al-Masad", 112: "Al-Ikhlas", 113: "Al-Falaq", 114: "An-Nas"
};

app.post('/api/find-ayahs', async (req, res) => {
  const { text } = req.body;
  const groqKey = process.env.GROQ_API_KEY;

  if (!text) return res.status(400).json({ error: 'Text is required' });

  try {
    // Step 1: Semantic Search via Python Microservice (STRICT RETRIEVAL)
    // This uses the embeddings to find the most semantically similar verses
    const searchResponse = await axios.post("http://localhost:5001/search", {
      query: text,
      top_k: 10
    });

    const candidateAyahs = searchResponse.data.map(a => ({
      ...a,
      surah_name: SURAH_NAMES[a.surah_number],
      verse_key: `${a.surah_number}:${a.ayah_number}`
    }));

    if (candidateAyahs.length === 0) {
      return res.json({ themes: "No relevant ayahs found in the index.", ayahs: [] });
    }

    // Step 2: Extract Themes using Groq (REASONING ONLY)
    const themeResponse = await axios.post("https://api.groq.com/openai/v1/chat/completions", {
      messages: [
        { role: "system", content: "Identify the Islamic themes in the following text. Respond with a brief summary." },
        { role: "user", content: text }
      ],
      model: "llama-3.3-70b-versatile"
    }, {
      headers: { "Authorization": `Bearer ${groqKey}` }
    });

    const themes = themeResponse.data.choices[0].message.content;

    // Step 3: Select Top 3 and provide Relevance Notes (STRICT NO-GENERATION)
    let rankings = [];
    try {
      const rankResponse = await axios.post("https://api.groq.com/openai/v1/chat/completions", {
        messages: [
          { 
            role: "system", 
            content: "You are an Islamic scholar. You will be provided with a speaker's text and a list of Quran ayahs retrieved from a database. Select exactly 3 ayahs that are most relevant to the speaker's intent. For each selected ayah, provide a one-sentence relevance note. STRICT RULE: Do not quote any verses not provided in the list. Respond ONLY in JSON: { \"ayahs\": [ { \"verse_key\": \"...\", \"relevance\": \"...\" } ] }" 
          },
          { 
            role: "user", 
            content: `Speaker's Text: ${text}\n\nRetrieved Ayahs:\n${candidateAyahs.map(a => `[${a.verse_key}] ${a.translation}`).join('\n')}` 
          }
        ],
        model: "llama-3.3-70b-versatile",
        response_format: { type: "json_object" }
      }, {
        headers: { "Authorization": `Bearer ${groqKey}` }
      });

      const parsedRank = cleanJSON(rankResponse.data.choices[0].message.content);
      rankings = parsedRank.ayahs || [];
    } catch (e) {
      console.error("Ranking Parse Error:", e.message);
      // Fallback to top 3 from search results if ranking fails
      rankings = candidateAyahs.slice(0, 3).map(a => ({ verse_key: a.verse_key, relevance: "Direct semantic match." }));
    }
    
    // Merge metadata back from our local source
    const finalAyahs = (rankings || []).map(r => {
      const original = candidateAyahs.find(a => a.verse_key === r.verse_key);
      return original ? { ...original, relevance: r.relevance } : null;
    }).filter(a => a !== null);

    // Step 4: Log for Ragas Evaluation (Optional logging)
    console.log(`[Ragas Log] Query: ${text}, Context_Keys: ${finalAyahs.map(a => a.verse_key).join(', ')}`);

    res.json({ themes, ayahs: finalAyahs });

  } catch (error) {
    console.error("RAG Pipeline Error:", error.message);
    res.status(500).json({ error: 'Failed to retrieve ayahs. Ensure the Python search service is running.' });
  }
});

app.listen(PORT, () => {
  console.log(`Node Server running on port ${PORT}`);
});
