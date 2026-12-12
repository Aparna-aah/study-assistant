\# Study Assistant



An AI study tool that turns your PDF notes into answers, summaries, flashcards, exam questions and quizzes. Everything comes only from the PDF you upload, and answers show the page numbers they were found on.



\*\*Live demo:\*\* \_https://github.com/Aparna-aah/study-assistant\_



!\[Screenshot](screenshots/ask.png)



\## Features



| Tab | What it does |

|---|---|

| Ask | Answers questions from your PDF and shows the pages used |

| Summary | Summarizes the whole PDF part by part, then gives the 5 key points |

| Flashcards | Creates Q and A cards, with a CSV download that works with Anki |

| Exam questions | Writes 2, 5 or 10 mark questions with model answers |

| Quiz | MCQs with scoring, explanations and best-score tracking |



Flashcards, exam questions and quizzes can focus on one topic or cover the whole PDF.



\## How it works



```

PDF -> extract text by page -> split into chunks -> embeddings -> FAISS index

&#x20;                                                                     |

question -> embedding -> find closest chunks -> Gemini -> answer + page numbers

```



\- \*\*Ask tab (RAG):\*\* only the few chunks closest to the question are sent to the LLM, so answers stay grounded in the PDF.

\- \*\*Summary tab:\*\* the whole document is read in sections, because a summary needs everything.

\- \*\*Flashcards, exam questions and quiz:\*\* chunks spread across the PDF are sent to the LLM, which returns JSON that the app turns into cards, questions and a scored quiz.



\## Tech stack



\- Python, Streamlit

\- sentence-transformers (`all-MiniLM-L6-v2`) for embeddings

\- FAISS for vector search

\- Google Gemini API for generation

\- pypdf for reading PDFs



\## Run it locally



1\. Clone the repo and open the folder.

2\. Create and activate a virtual environment:

&#x20;  ```

&#x20;  python -m venv venv

&#x20;  venv\\Scripts\\activate

&#x20;  ```

3\. Install the libraries:

&#x20;  ```

&#x20;  pip install -r requirements.txt

&#x20;  ```

4\. Get a free API key from \[Google AI Studio](https://aistudio.google.com) and set it:

&#x20;  ```

&#x20;  $env:GEMINI\_API\_KEY="your\_key\_here"

&#x20;  ```

&#x20;  (On Mac or Linux: `export GEMINI\_API\_KEY="your\_key\_here"`)

5\. Start the app:

&#x20;  ```

&#x20;  streamlit run app.py

&#x20;  ```



If you get a "model not found" error, set `GEMINI\_MODEL` to a current model name from Google AI Studio.



\## Testing



\_Fill this in with your own numbers.\_



| PDF | Questions asked | Correct answers | Notes |

|---|---|---|---|

| Example: KTU module notes | 10 | 9 | One answer missed a table |



\- Asked a question that is not in the PDF: the app replies "Not found in the document."



\## Limitations



\- Scanned PDFs (images with no text) are not supported.

\- Tables in PDFs can come out messy.

\- The free Gemini tier has rate limits, so the Summary tab can take a minute.



\## Ideas for later



\- OCR for scanned PDFs

\- Support for several PDFs at once

\- Saving flashcards and quiz history between sessions

