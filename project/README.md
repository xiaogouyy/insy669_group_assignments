# Restaurant recommendations from Yelp reviews

This project recommends Philadelphia restaurants using Yelp reviews. It has two notebooks:

- `Part1_Occasion_Tag_Models.ipynb` cleans the Yelp data, trains one classifier per occasion (romantic, good for kids, good for groups, loud), predicts missing occasion tags, ranks restaurants by occasion and scores review sentiment.
- `Part2_RAG_Chatbot.ipynb` builds a chatbot. You describe what you want in plain English, it searches the reviews, and Gemini writes a recommendation that quotes them.

Part 2 uses the output of Part 1, so run Part 1 first.

## Folder structure

```
README.md
notebooks/
    Part1_Occasion_Tag_Models.ipynb
    Part2_RAG_Chatbot.ipynb
    .env.example                 template for your Gemini API key
data/
    raw/                         put the Yelp JSON files here (step 2 below)
    evaluation/eval_queries.csv  the 15 test questions for the chatbot
results/
    rag_chatbot/
        relevance_judgments.csv  our hand-made relevance judgments
        old_recommender_top5.csv top 5 of the Part 1 recommender for each test question
docs/
```

Keep this structure. The notebooks find the data by looking one folder up from `notebooks/`. The other folders (`data/processed/`, `data/model/`, `data/chunks/` and the rest of `results/`) are created when you run the notebooks.

If `data/model/`, `data/chunks/` and `results/` are already there, as in our repository, you can skip the raw data and use the chatbot right away. See "Use the chatbot without the raw data" below.

## 1. Set up Python

We used Python 3.14. Create a virtual environment in this folder and install the packages:

```
python -m venv .venv
.venv\Scripts\activate          (on macOS or Linux: source .venv/bin/activate)
pip install pandas numpy scipy scikit-learn joblib nltk matplotlib sentence-transformers google-genai python-dotenv gradio jupyter
python -c "import nltk; nltk.download('vader_lexicon')"
```

The last line downloads the word list that VADER needs in Part 1 Step 6. Part 1 downloads the other NLTK data it needs by itself.

These are the versions we used: pandas 3.1.1, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, nltk 3.10.4, joblib 1.6.0, matplotlib 3.11.2, sentence-transformers 5.7.0, google-genai 3.8.0, gradio 6.17.3.

When you open a notebook in Jupyter or VS Code, select this environment as the kernel.

## 2. Get the Yelp data

1. Go to https://business.yelp.com/data/resources/open-dataset/, accept the terms and download the JSON version of the dataset (`Yelp-JSON.zip`).
2. Unzip it, then unzip the `yelp_dataset.tar` inside.
3. Copy these three files into `data/raw/`:
   - `yelp_academic_dataset_business.json`
   - `yelp_academic_dataset_review.json`
   - `yelp_academic_dataset_tip.json`

The review file is about 5 GB. You do not need the other files from the download.

## 3. Get a Gemini API key

Part 2 uses Gemini to read the request and write the answer.

1. Create a free key at https://aistudio.google.com/apikey.
2. In `notebooks/`, copy `.env.example` to a new file called `.env`.
3. Paste your key after `GEMINI_API_KEY=`.

Do not share `.env` or put it in a public repository.

## 4. Run Part 1

Open `notebooks/Part1_Occasion_Tag_Models.ipynb` and run all cells from top to bottom. It has six steps:

| Step | What it does | Writes to |
|---|---|---|
| 1 | reads the raw Yelp data, keeps Philadelphia restaurants with at least 10 reviews, cleans the text and extracts the labels | `data/processed/` |
| 2 | keeps the 35 most recent reviews per restaurant and makes the train/test split | `data/model/` |
| 3 | trains and tunes Naive Bayes, logistic regression and KNN for each label (takes a few minutes) | `results/` |
| 4 | refits the best models, predicts missing labels and shows the top words | `results/evaluate_the_data/` |
| 5 | ranks restaurants for the occasions you pick | (no files) |
| 6 | compares VADER with a TF-IDF logistic model for review sentiment | `results/` |

## 5. Run Part 2

Open `notebooks/Part2_RAG_Chatbot.ipynb` and run the cells from top to bottom.

- Step 1 builds the review chunks in `data/chunks/`. The first time, it reads the 5 GB review file and saves the reviews of our restaurants in `data/raw/philadelphia_restaurant_reviews.csv`, so later runs are faster.
- Step 2 is the chatbot. The first run downloads the embedding model (`all-MiniLM-L6-v2`) and embeds all review chunks, which takes about 10 minutes on a laptop CPU. The embeddings are saved in `data/chunks/chatbot_index/` and reused after that.

Sections 7 and 8 of Step 2 evaluate the chatbot. Section 7 sends the 15 test questions to Gemini and saves the answers in `results/rag_chatbot/`. Section 8 compares the retrieved restaurants with our hand-made judgments in `relevance_judgments.csv`. These judgments were made for the restaurants in our own run, so if Gemini reads a question differently and the chatbot retrieves other restaurants, the check in section 8 stops with an error. The scores in our report come from our run, and the notebook shows its saved output.

## 6. Use the chatbot

Run the cell in section 9 ("Chat page") of Part 2. A page opens in your browser. If it does not, open the local link printed under the cell (for example `http://127.0.0.1:7860`).

Type a request in English, for example:

- `Can you recommend a quiet Chinese restaurant for a birthday dinner with my friends?`
- `Where can we go for a romantic date night with good pasta?`

You can then refine it, for example `Something cheaper please, and not the first place you suggested.` The panel on the right shows how the chatbot read your request, which filters it used, how it ranked the restaurants and which reviews Gemini saw.

When you are done, run the last cell (`demo.close()`) to stop the page.

## Use the chatbot without the raw data

Our repository already contains the files the chatbot needs (`data/chunks/`, `data/model/` and `results/`). To try the chatbot without downloading the Yelp data:

1. Set up Python (step 1) and add your Gemini key (step 3).
2. Open `Part2_RAG_Chatbot.ipynb` and skip Step 1.
3. Run the cells of Step 2 from the first code cell through section 6, then run section 9.

Skip section 7 here. It would overwrite our saved results in `results/rag_chatbot/`.

## Notes

- Free Gemini keys have a small daily limit (about 20 requests a day for `gemini-3.5-flash`), and each chat message uses two requests. If you get error 429 `RESOURCE_EXHAUSTED`, set `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env` or wait until the next day.
- The data only covers Philadelphia, and the reviews end in January 2022. Some restaurants may have closed since then.
- The chatbot is built for English questions.
