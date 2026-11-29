# ocr-service

Reads text from images and scanned PDFs for document intake. Self-contained: Tesseract 5 (Apache 2.0) with the
Hebrew and English `tessdata_best` models, Pillow and numpy for clean-up, Poppler (`pdftoppm`) to render PDF pages.
No vendor API, no cloud-specific feature. Anything that runs a Docker image can host it.

## API
- `GET /health` -> `{"ok":true,"engine":"tesseract 5.x"}`
- `POST /ocr` with the raw file as the body (image of any common type, or a PDF), header `Authorization: Bearer $OCR_SERVICE_TOKEN`
  -> `{"text","confidence","pages","page_confidence","engine"}`. `confidence` is the mean Tesseract word confidence, 0 to 100.
  Errors: 401 bad token, 413 empty or too large, 422 unreadable (corrupt) file.

## Run it
```
docker build -t meshutaf-ocr ocr-service
docker run -p 8080:8080 -e OCR_SERVICE_TOKEN=change-me meshutaf-ocr
curl -H "Authorization: Bearer change-me" --data-binary @scan.png localhost:8080/ocr
```
Without Docker: install `tesseract-ocr`, Hebrew data, `poppler-utils`, then `pip install -r requirements.txt && python server.py`.

Settings (environment): `OCR_SERVICE_TOKEN`, `PORT` (8080), `OCR_LANG` (`heb+eng`), `OCR_MAX_BYTES` (15 MB), `OCR_MAX_PAGES` (8), `OCR_CONCURRENCY` (1).

## Using it from an app
Send images or scanned PDFs to `POST /ocr` with the bearer token and use the returned text and confidence. Treat low confidence as a reason for human review; the confidence is a mean word score and can be high on photos where words were missed.

## Hosting on Render (free)
`render.yaml` in this folder defines a free Docker web service. Free instances have 512 MB RAM and 0.1 CPU, sleep after 15 minutes without traffic
and need about a minute to wake, so OCR of a page can take tens of seconds. Move the same image to any paid or own host when volume grows.
