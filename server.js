
require("dotenv").config();

const express = require("express");
const path = require("path");

const app = express();

app.use(express.json({ limit: "20kb" }));
app.use(express.static(path.join(__dirname, "public")));

const GROQ_API_KEY = process.env.GROQ_API_KEY;
const GROQ_MODEL =
  process.env.GROQ_MODEL || "llama-3.3-70b-versatile";

// ===================================
// 1. RESUME KNOWLEDGE BASE
// ===================================

const resume = `
Name: POTRISELVAN S
Position: Data Analyst | AI & Data Science Student
Location: Mannargudi, Tamil Nadu.

Professional Summary:
B.Tech AI and Data Science student.
Knowledge of Python, SQL, Excel and Power BI.
Interested in data analysis and visualization.

Technical Skills:
Python, SQL, Pandas, NumPy, EDA,
Power BI, Excel, Google Colab,
Jupyter Notebook, Git and GitHub.

Experience:
Data Analytics Intern at NextGen EduTantr,
Bangalore.
Worked on data cleaning, preprocessing,
analysis, reporting and Power BI dashboards.
Used KPIs, charts and filters.

Project 1: Sales Data Analysis.
Technologies: Python, SQL, Excel, Power BI.
Cleaned and analyzed sales data.
Identified product, category, region and profit trends.
Used Pandas and SQL.
Developed an interactive Power BI dashboard.

Project 2: Cybersecurity Log and Attack Analytics.
Technologies: Python, SQL, Power BI.
Analyzed cybersecurity logs.
Identified attack patterns and severity levels.
Used Python for data cleaning.
Used SQL for log analysis.
Developed a Power BI dashboard.

Education:
B.Tech Artificial Intelligence and Data Science.
2024-2028.
RVS College of Engineering and Technology,
Coimbatore.

Certifications:
Data Analytics - NextGen EduTantr, 2026.
Data Analytics for Beginners - UpSkill Campus,
August 2026.

Languages:
Tamil - Native.
English - Proficient.
`;

// ===================================
// 2. CHUNKING
// ===================================

function createChunks(text, size = 70, overlap = 15) {
  const words = text.split(/\s+/);
  const chunks = [];

  for (let i = 0; i < words.length; i += size - overlap) {
    chunks.push(words.slice(i, i + size).join(" "));

    if (i + size >= words.length) break;
  }

  return chunks;
}

const chunks = createChunks(resume);

// ===================================
// 3. TEXT PROCESSING
// ===================================

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(word => word.length > 1);
}

const documents = chunks.map(content => ({
  content,
  tokens: tokenize(content)
}));

// ===================================
// 4. TF-IDF VECTORS
// ===================================

const vocabulary = new Set();

documents.forEach(doc => {
  doc.tokens.forEach(word => vocabulary.add(word));
});

const idf = {};

for (const word of vocabulary) {
  const count = documents.filter(
    doc => doc.tokens.includes(word)
  ).length;

  idf[word] =
    Math.log(1 + documents.length / (1 + count));
}

function createVector(tokens) {
  const frequency = {};

  tokens.forEach(word => {
    frequency[word] = (frequency[word] || 0) + 1;
  });

  const vector = {};

  for (const word of Object.keys(frequency)) {
    if (!idf[word]) continue;

    vector[word] =
      (frequency[word] / tokens.length) * idf[word];
  }

  return vector;
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (const word in a) {
    dot += a[word] * (b[word] || 0);
    normA += a[word] ** 2;
  }

  for (const word in b) {
    normB += b[word] ** 2;
  }

  if (!normA || !normB) return 0;

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

documents.forEach(doc => {
  doc.vector = createVector(doc.tokens);
});

// ===================================
// 5. RETRIEVAL
// ===================================

function retrieveContext(question) {
  const queryVector = createVector(tokenize(question));

  return documents
    .map(doc => ({
      content: doc.content,
      score: cosineSimilarity(queryVector, doc.vector)
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .filter(item => item.score > 0)
    .map(item => item.content)
    .join("\n\n");
}

// ===================================
// 6. GROQ API
// ===================================

async function askGroq(question, context) {
  const response = await fetch(
    "https://api.groq.com/openai/v1/chat/completions",
    {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${GROQ_API_KEY}`
      },

      body: JSON.stringify({
        model: GROQ_MODEL,

        messages: [
          {
            role: "system",
            content: `
You are Potriselvan's professional Resume AI Assistant.

Answer using ONLY the resume context below.

Rules:
1. Never invent experience or qualifications.
2. If information is unavailable, say
   "This information is not mentioned in my resume."
3. Be professional and friendly.
4. Use simple English.
5. Answer interview questions in first person.
6. Do not claim skills that are not in the context.

RESUME CONTEXT:
${context || "No relevant resume information was retrieved."}
`
          },
          {
            role: "user",
            content: question
          }
        ],

        temperature: 0.2,
        max_tokens: 500
      })
    }
  );

  if (!response.ok) {
    const error = await response.text();
    throw new Error(error);
  }

  const data = await response.json();

  return data.choices[0].message.content;
}

// ===================================
// 7. CHAT ROUTE
// ===================================

app.post("/api/chat", async (req, res) => {
  try {
    const question = req.body.question;

    if (
      typeof question !== "string" ||
      !question.trim() ||
      question.length > 2000
    ) {
      return res.status(400).json({
        error: "Enter a valid question (maximum 2000 characters)."
      });
    }

    const context = retrieveContext(question);

    const answer = await askGroq(question, context);

    res.json({
      answer,
      source: "Resume RAG Knowledge Base"
    });

  } catch (error) {
    console.error("Groq error:", error.message);

    res.status(500).json({
      error: "AI request failed. Check your Groq API configuration."
    });
  }
});

// ===================================
// 8. HEALTH CHECK
// ===================================

app.get("/api/health", (req, res) => {
  res.json({
    status: "online",
    provider: "Groq",
    rag: "TF-IDF retrieval",
    chunks: documents.length
  });
});

// ===================================
// 9. EXPORT FOR VERCEL
// ===================================

module.exports = app;

// LOCAL SERVER
if (require.main === module) {
  if (!GROQ_API_KEY) {
    console.error("GROQ_API_KEY is missing in .env");
    process.exit(1);
  }

  const PORT = process.env.PORT || 3000;

  app.listen(PORT, () => {
    console.log("Resume AI server started!");
    console.log(`http://localhost:${PORT}`);
    console.log(`RAG chunks: ${documents.length}`);
  });
}
