# ASR Web App (FastAPI + HTML/JS)

เว็บสำหรับถอดเสียงเป็นข้อความ ใช้โมเดลเริ่มต้น [paxalabs/paxa-poopeyasr-50m](https://huggingface.co/paxalabs/paxa-poopeyasr-50m)
(ไทย / อังกฤษ / พูดสลับภาษา) และเปลี่ยนโมเดลได้ใน `config.yaml` เช่น [geniustree/pruksa](https://huggingface.co/geniustree/pruksa)

| โมเดล | backend | ขนาดดาวน์โหลด | พูดสด | เวลาต่อพยางค์/token |
|---|---|---|---|---|
| `paxalabs/paxa-poopeyasr-50m` | `infer_py` | ~200 MB (fp32) | ได้ | ได้ |
| `geniustree/pruksa` | `nemo_onnx` (ONNX int8, CPU) | ~650 MB | ไม่ได้ (เป็นโมเดลแบบ offline) | ได้ (ระดับ token) |

## ความสามารถ
- **อัปโหลดไฟล์**: รองรับทุกฟอร์แมตที่ browser เล่นได้ (wav, mp3, m4a, ogg, webm, mp4 …) โดย browser จะแปลงเป็น WAV 16 kHz mono ก่อนส่ง จึงไม่ต้องติดตั้ง ffmpeg
- **อัดเสียง**: อัดจากไมโครโฟน แล้วถอดเสียงเมื่อกดหยุด
- **พูดสด**: ส่งเสียงผ่าน WebSocket แล้วข้อความจะขึ้นระหว่างที่พูด (ใช้ได้เมื่อโมเดลรองรับ streaming เช่น Paxa)
- แสดงพยางค์พร้อมเวลา คลิกที่พยางค์เพื่อเล่นเสียงจากตรงนั้นได้ และ export เป็น .txt / .srt / .json
- เสียงที่ยาวกว่า `max_chunk_seconds` จะถูกตัดเป็นท่อนตรงช่วงที่เงียบที่สุด
- **เมนูโมเดลมุมขวาบน**: เลือกโมเดล (จาก `model.choices` หรือระบุเอง) และ device แล้วโหลดได้ทันทีโดยไม่ต้องรีสตาร์ท
  - ระบบตรวจก่อนว่าโมเดลใช้ได้ไหม และเปิดปุ่ม "โหลดโมเดล" ให้เฉพาะโมเดลที่ใช้ได้
  - ระหว่างโหลด ระบบยังใช้โมเดลเดิมถอดเสียงต่อได้ ถ้าโหลดไม่สำเร็จก็ใช้โมเดลเดิมต่อ
  - ติ๊ก "บันทึกเป็นค่าเริ่มต้น" เพื่อเขียน `model.id` / `model.device` ลง `config.yaml` (comment ในไฟล์ไม่หาย)
- **เปรียบเทียบข้อความ** (แท็บด้านบน): เทียบผลถอดเสียงตั้งแต่ 2 ไฟล์ขึ้นไป (.txt / .srt / .vtt / .json, ผลถอดเสียงล่าสุด หรือวางข้อความเอง)
  - ไม่สนช่องว่างและการขึ้นบรรทัดใหม่ เทียบทีละตัวอักษร (เลือกได้ว่าจะไม่สนตัวพิมพ์เล็ก/ใหญ่ และเครื่องหมายวรรคตอน)
  - ตัวเลือกตัวเลข: แปลงเลขเป็นคำอ่าน (`1,250` → `หนึ่งพันสองร้อยห้าสิบ`) หรือคำอ่านเป็นเลข (`ยี่สิบเอ็ด` → `21`) ก่อนเทียบ เลขที่ขึ้นต้นด้วย 0 เช่นเบอร์โทร อ่านทีละตัว (`081` ↔ `ศูนย์แปดหนึ่ง`) ตัวแปลงอยู่ใน `frontend/thai-numbers.js`
  - เลือกไฟล์ต้นฉบับ แล้วแสดง % ตรงกัน, CER (แทนที่/ขาด/เกิน ตาม Levenshtein) และไฮไลต์จุดที่ต่าง
  - ตั้งแต่ 3 ไฟล์ขึ้นไป จะมีตารางความตรงกันทุกคู่ ทั้งหมดคำนวณใน browser ไม่ส่งข้อความไป server
- **ตรวจสอบโมเดลก่อนใช้**: ถ้าโมเดลใน config ใช้ไม่ได้ จะแจ้งบนหน้าเว็บว่าตกที่ขั้นตอนไหน และ server ไม่ล่ม

## ติดตั้งและรัน
```bash
pip install -r requirements.txt
copy config.example.yaml config.yaml     # Linux/macOS: cp config.example.yaml config.yaml
python run.py          # รัน backend + frontend ตาม port ใน config.yaml
```
`config.yaml` อยู่ใน `.gitignore` (อาจมี `hf_token`) ถ้าเพิ่ม key ใหม่ใน config ให้แก้ `config.example.yaml` ด้วย
แล้วเปิด http://localhost:5500

ถ้าจะรันแยกกัน:
```bash
python run.py --only backend
python run.py --only frontend
```

> **โมเดล Paxa เป็นแบบ gated**: ต้องเข้าไปกดยอมรับเงื่อนไขที่หน้าโมเดลบน Hugging Face ก่อน แล้วตั้ง token ด้วยวิธีใดวิธีหนึ่งต่อไปนี้: รัน `huggingface-cli login`, ตั้ง env `HF_TOKEN`, หรือใส่ `model.hf_token` ใน config
> Weights ของทั้ง Paxa และ Pruksa ใช้สัญญาอนุญาต CC BY-SA 4.0 ต้องให้เครดิต ("Paxa PoopeyASR by Paxa Labs" / "Pruksa by Genius-Tree")

## config.yaml
| key | ความหมาย |
|---|---|
| `model.id` | Hugging Face repo id หรือ path ของโฟลเดอร์ในเครื่อง |
| `model.choices` | รายชื่อโมเดลในเมนูมุมขวาบน |
| `model.backend` | `auto` / `infer_py` / `nemo_onnx` / `ctranslate2` / `transformers` |
| `model.options.weights` | (infer_py) `fp32` / `bf16` / `int8` |
| `model.options.onnx_variant` | (nemo_onnx) เลือกชุดไฟล์ ONNX ถ้า repo มีหลายชุด เช่น `int8` |
| `model.options.language` / `compute_type` / `beam_size` / `vad_filter` / `transcribe_kwargs` | (ctranslate2) ค่าเริ่มต้น `th` / `default` / `5` / `false` / `{}` |
| `model.device` | `auto` / `cpu` / `cuda` |
| `model.trust_remote_code` | ต้องเป็น `true` ถ้าจะใช้ backend `infer_py` เพราะ backend นี้รัน `infer.py` จาก repo ของโมเดล โดยมีผลเฉพาะโมเดลที่อยู่ใน `model.id` หรือ `model.choices` เท่านั้น โมเดล infer_py อื่นที่พิมพ์ในหน้าเว็บจะถูกปฏิเสธ และโค้ดของมันจะไม่ถูกรัน |
| `server.allow_model_switch` | อนุญาตให้เปลี่ยนโมเดล / device จากเมนูมุมขวาบน |
| `server.backend.port` / `server.frontend.port` | port ของ API และของหน้าเว็บ (ต้องไม่ซ้ำกัน) |
| `server.public_backend_url` | URL ของ backend ที่ browser ใช้ ถ้าอยู่หลัง reverse proxy |
| `limits.*` | ขนาดไฟล์และความยาวเสียงสูงสุด |

หน้าเว็บอ่านที่อยู่ของ backend จาก `/config.js` ซึ่งสร้างจาก `config.yaml` จึงกำหนด port ไว้ที่เดียว

### เปลี่ยนโมเดล
**จากหน้าเว็บ**: คลิกชื่อโมเดลที่มุมขวาบน → เลือกโมเดลและ device → กด "โหลดโมเดล"

**จาก config**:
1. ตรวจก่อนว่าโมเดลใช้ได้ไหม: เลือก "ระบุโมเดลอื่นเอง…" ในเมนูมุมขวาบน หรือรัน
   ```bash
   python check_model.py openai/whisper-small          # ตรวจเฉพาะ metadata
   python check_model.py openai/whisper-small --full   # ดาวน์โหลด โหลด และลองถอดเสียงจริง
   ```
2. แก้ `model.id` ใน `config.yaml`
3. กด **Reload model** บนหน้าเว็บ หรือรีสตาร์ท ถ้าโมเดลใหม่ใช้ไม่ได้ ระบบจะใช้โมเดลเดิมต่อและแจ้งสาเหตุ

ขั้นตอนตรวจสอบมีดังนี้: (1) มีโมเดลนี้อยู่จริงและมีสิทธิ์เข้าถึง (private/gated) → (2) เป็นงาน `automatic-speech-recognition` และมีไฟล์หรือสถาปัตยกรรมที่ backend รองรับ → (3) ดาวน์โหลดและโหลดได้ → (4) smoke test ด้วยการถอดเสียงทดสอบ 1 วินาที

โมเดลที่ใช้ได้มี 4 แบบ:
- **infer_py**: repo ที่มี `infer.py` (มีคลาส `Model.load()` และ `.transcribe()`) + `config.json` + weights แบบ Paxa
- **nemo_onnx**: NeMo FastConformer RNN-T ที่ export เป็น ONNX (`encoder*.onnx` + `decoder_joint*.onnx` + `tokens.txt` ในโฟลเดอร์เดียวกัน) แบบ Pruksa
  - รันด้วย `onnxruntime` อย่างเดียว ไม่ต้องติดตั้ง NeMo ไม่รันโค้ดจาก repo จึงไม่ต้องตั้ง `trust_remote_code`
  - ถอดรหัสแบบ greedy (Pruksa วัด CER ที่ประกาศไว้ด้วย beam search จึงอาจแม่นกว่าที่นี่เล็กน้อย)
  - ตัดเสียงเป็นท่อนละไม่เกิน 28 วินาทีอัตโนมัติ ตามคำแนะนำของ Pruksa
  - ใช้ไฟล์ `.nemo` ไม่ได้ ใช้ได้เฉพาะ ONNX
- **ctranslate2**: Whisper ที่แปลงด้วย `ct2-transformers-converter` แล้ว (`model.bin` + `vocabulary.json` + `config.json` ที่มี `lang_ids`) รันด้วย `faster-whisper`
  - ไม่รันโค้ดจากโฟลเดอร์โมเดล ใช้ได้ทั้ง CPU และ GPU ตัดเสียงเป็นท่อนละไม่เกิน 30 วินาที โหมดพูดสดใช้ไม่ได้
  - ถ้าเสียงมีช่วงเพลงหรือเงียบนาน แล้วโมเดลแต่งข้อความขึ้นมาเอง ลองตั้ง `vad_filter: true`
- **transformers**: Whisper, Wav2Vec2, HuBERT, SeamlessM4T และโมเดลอื่นที่เป็น CTC หรือ speech-seq2seq (โหมดพูดสดใช้ไม่ได้)

## API
| method | path | |
|---|---|---|
| GET | `/api/health` | สถานะโมเดล (`loading` / `ready` / `error`) |
| POST | `/api/transcribe` | multipart `file` (WAV/FLAC/OGG) → `{text, syllables, duration, elapsed, rtf}` |
| WS | `/api/stream` | ส่ง float32 PCM ตาม sample rate ของโมเดล แล้วส่ง `{"type":"end"}` เมื่อจบ จะได้ `partial` ระหว่างทางและ `final` ตอนจบ |
| POST | `/api/model/check` | `{model_id, backend?}` ตรวจสอบโมเดลโดยไม่ดาวน์โหลดและไม่รันโค้ด |
| POST | `/api/model/reload` | อ่าน config ใหม่แล้วโหลดโมเดล |
| GET | `/api/models` | รายการโมเดลในเมนู device ที่เครื่องนี้ใช้ได้ และโมเดลที่ใช้อยู่ |
| POST | `/api/model/load` | `{model_id, device, save}` ตรวจโมเดลแล้วเปลี่ยนโมเดล / device (`save: true` = บันทึกลง config.yaml) |

เอกสาร API แบบ interactive อยู่ที่ `http://localhost:<backend port>/docs`

## หมายเหตุ
- ไมโครโฟนใช้ได้เฉพาะเมื่อเปิดหน้าเว็บผ่าน `localhost` หรือ `https` ถ้าจะให้เครื่องอื่นในวง LAN ใช้ ให้ตั้ง host เป็น `0.0.0.0` และวาง HTTPS reverse proxy ไว้ข้างหน้า
- โมเดล Paxa เทรนกับคลิปที่ยาวไม่เกิน 30 วินาที เสียงยาวจึงถูกแบ่งเป็นท่อนอัตโนมัติ
