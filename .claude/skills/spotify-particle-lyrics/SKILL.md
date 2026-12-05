name: spotify-particle-lyrics
description: Make a 16:9 lyric video in four looks (tilted Spotify lyrics card with glowing sparks, a monochrome particle-portrait that morphs between two photos with kinetic red/white lyrics, gold motion-graphic lyrics, and a black-and-white rain-on-glass music player) from a song MP3, its lyrics, 1-2 photos, the Spotify logo PNG and a reference reel. Use whenever the user runs /spotify-particle-lyrics or asks for a Spotify-style lyric video, particle portrait lyric video, kinetic typography lyrics, or a "Kalyani style" video, even if they don't name every look. Everything is drawn in code (HTML canvas, headless Chrome, ffmpeg) and every word is timed by forced alignment.
argument-hint: "[song.mp3] [lyrics.txt] [photo1] [photo2] [spotify-logo.png] [reference-reel.mp4]"

spotify-particle-lyrics

Builds a 1920x1080, 30 fps lyric video in four looks, in the style of the Kalyani video (ARJN x KDS x Fifty4 x Ronn ft. Shreya Ghoshal):

1. Spotify card: tilted maroon lyrics card, every sung word lights up with glowing sparks.
2. Particle portrait: artists' photo as a white stipple portrait on near-black that morphs into a second photo, red-and-white kinetic lyrics on the right that dance on the beat.
3. Spotify card again, then
4. Motion graphics: gold serif words changing fast with blur, a moon on a starfield, a curved lyric wall that turns like a cylinder. Used for the sung (singer) part.
5. Rain ending: black-and-white blurred music player seen through rain-covered glass.

Default section order: Spotify card -> particles -> Spotify again -> motion graphics -> rain ending. The user approves or changes it in step 1.

Hard rules (every run)

• Draw everything in code. One HTML page with canvas/WebGL, rendered frame by frame in headless Chrome, encoded with ffmpeg. No stock footage, no image generators, no downloaded assets except fonts and the user's own files. The look must be the same on every run.
• Never guess word timings. Every word comes from forced alignment (torchaudio MMS_FA) on the separated vocal track.
• Show a contact sheet of stills before the full render and wait for approval.
• Ask before overwriting any existing file. List the conflicts, offer a new versioned name (_v2) or overwrite.
• Deterministic frames. renderFrame(t) must be a pure function of time t (see "Render architecture"). No Math.random, Date.now, requestAnimationFrame state, or particle simulation that accumulates across frames.
• No artist names on screen during the particle section. Names appear only on the Spotify card.
• Show each lyric only once on screen. Never draw the same word as a second big element at the same time (see the ledger check in look 4).
• Final deliverables: 1920x1080 30 fps MP4 with the original audio (short fade in and out), plus a 720p copy under 20 MB for WhatsApp.

Inputs

Parse $ARGUMENTS and any attached files. Identify by extension and content:

Role	Needed	Notes
Song	MP3 (or a clip of it)	If it is a clip, the video length equals the clip length. Do not assume it starts at 0:00 of the full song.
Lyrics	text, one line per lyric line	Keep the user's line breaks. Romanized text works best (see alignment).
Photo 1	artists	Source of the particle portrait.
Photo 2	optional	Morph target. If missing, ask once; default is to morph into the stippled cover art.
Spotify logo	PNG with transparent bars	The bars are transparent, so it needs white behind it (see look 1).
Reference reel	video	For the motion-graphic style (step 2).
Cover art	optional	If not supplied, use the MP3's embedded art (ffmpeg -i song.mp3 -an -vcodec copy cover.jpg). If none, ask.

If something is missing, ask for everything missing in one message. Also confirm the song title and artist credits as they should appear on the Spotify card.

Work in lyricvideo/<song-slug>/ with input/, work/ (alignment, stems, points, frames) and out/. Copy inputs into input/ (check before overwriting).

Setup check

Run once and report only what is missing:

ffmpeg -version | head -1; python3 -c "import torch, torchaudio, librosa, demucs, numpy, scipy, PIL, cv2; print(torchaudio.__version__)"
python3 -c "import rembg" ; node -v; python3 -c "import playwright"   # or: npx puppeteer
fc-list | grep -iE "Inter|Instrument Serif"

Install missing Python packages with pip (demucs rembg onnxruntime librosa opencv-python-headless playwright, then playwright install chromium). Fonts needed as local files: Inter (Bold 700 and Black 900) and Instrument Serif Italic. If absent, fetch them (Google Fonts or @fontsource/inter, @fontsource/instrument-serif) into work/fonts/ and load via @font-face from the local server. If there is no network and no fonts, ask the user. Never fall back silently to another font.

Chrome flags for headless GPU-less rendering: --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist --hide-scrollbars, viewport 1920x1080, deviceScaleFactor: 1. Serve the page from a small local python3 -m http.server so images and fonts load without canvas tainting.

Step 1: Audio analysis, alignment, sections

1a. Separate stems

python3 -m demucs -n htdemucs -o work/stems input/song.mp3

Use the 4-stem model: vocals.wav for alignment and pitch, drums.wav for kicks.

1b. Force-align every word

Use torchaudio MMS_FA. Lyrics must be reduced to lowercase a-z and apostrophes for the model, while keeping the original display text for rendering.

import torch, torchaudio, json
from torchaudio.pipelines import MMS_FA as bundle

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = bundle.get_model().to(dev); tokenizer = bundle.get_tokenizer(); aligner = bundle.get_aligner()
wav, sr = torchaudio.load("work/stems/htdemucs/song/vocals.wav")
wav = torchaudio.functional.resample(wav.mean(0, keepdim=True), sr, bundle.sample_rate)
with torch.inference_mode():
    emission, _ = model(wav.to(dev))          # chunk with overlap if memory fails (>5 min)
spans = aligner(emission[0], tokenizer(norm_words))   # norm_words: list of cleaned words
ratio = wav.size(1) / emission.size(1) / bundle.sample_rate
# per word: start = spans[i][0].start*ratio, end = spans[i][-1].end*ratio,
# score = mean of token scores

Romanize non-Latin lyrics with uroman for the model input only. Write work/words.json:
[{"i":0,"text":"Tum","start":12.34,"end":12.61,"score":0.93,"line":0}, ...].

Quality gates (do not skip):

• Starts strictly non-decreasing; no word shorter than 40 ms or longer than 4 s unless it is a held note (check the pitch track).
• Flag words with mean score < 0.5 and any line whose words are bunched together. If many are flagged, redo alignment per line inside a +/-2 s window around the coarse result.
• Print the flagged words with timestamps and ask the user to confirm or correct. Never paper over a bad alignment.
• Save work/words_debug.srt so the user can check timings in a player.

1c. Beat, tempo, kicks

y, sr = librosa.load("work/stems/htdemucs/song/drums.wav", sr=22050)
tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
low = librosa.effects.preemphasis(y)  # then low-pass <150 Hz (scipy butter) for kicks
kicks = librosa.onset.onset_detect(y=low_passed, sr=sr, units="time", backtrack=False)

Save work/audio.json with beats, kicks, tempo, and per-frame envelopes at 30 fps (bass, onset, kick as a decaying 0..1 pulse: kick[f] = max over kicks of exp(-(t-k)/0.12)). The renderer reads these arrays, it never analyzes audio itself.

1d. Rap vs sung per line

For each lyric line compute: words per second, mean word duration, voiced fraction and pitch movement from librosa.pyin on the vocal stem (fast and flat pitch = rap; long held vowels, glides and wide pitch range = sung). Print a table:

line | time | words/s | pitch range (semitones) | verdict (rap/sung) | confidence

1e. Propose sections

Propose timed sections (snap boundaries to the nearest kick): Spotify card -> particles -> Spotify again -> motion graphics -> rain ending. Rule of thumb: rap lines go to particles, the singer's lines go to motion graphics, the last 15-25 s become the rain ending. Also propose the morph word (a strong hook word in the particle section) and the blow-apart moment (end of particle section). Ask the user to approve or edit. Save the result to work/sections.json.

Step 2: Analyze the reference reel

mkdir -p work/ref && ffmpeg -i input/reference.mp4 -vf fps=2,scale=960:-1 work/ref/f_%04d.jpg

View every frame (in batches), plus extra frames at 10 fps around any transition that is unclear. Write work/reference-notes.md with concrete values:

• Fonts: family guess, weight, case, italic or not, size relative to frame height, letter spacing.
• Colours: sample real hex values (k-means on frames) for text gold, background, moon, glow.
• Word timing: how long each word stays, how many words on screen, how they stack, whether words change on beats (compare to the song's beat grid if the reel has audio).
• Transitions: blur in/out durations, scale and tracking changes, flashes, cuts.
• Camera: zoom, drift, rotation, cylinder wall speed and direction, moon size and position, star density and motion.

Motion graphics (look 4) copies these notes. If a value is unclear from 2 fps frames, extract more frames rather than guess. Summarize the notes to the user in 8-10 lines.

Render architecture

One file work/player.html plus work/data.json (words, sections, audio envelopes, point clouds) and images.

• window.renderFrame(t) draws the whole 1920x1080 frame for time t seconds. window.ready is a promise that resolves after fonts (document.fonts.load for each face), images and data are loaded.
• Pure function of t: all randomness comes from hash(seed, a, b) (mulberry32 or a hash like fract(sin(...)) replacement with integer hashing). Sparks, embers, drops, stars: each element's position at time t is a closed form of its spawn time, its hash-derived velocity and t - spawn. Embers loop with mod. This is what lets frames render in any order and in parallel.
• Layers are separate offscreen canvases (card layer, portrait layer, text layer, scene layer). Compose to the main canvas. Use ctx.filter = "blur(Npx)" for blur and globalCompositeOperation = "lighter" for glows and sparks.
• WebGL (swiftshader) is used for two passes only: the 3D card projection and the rain refraction shader. Everything else is 2D canvas.
• Driver (work/render.py, Playwright): open the page, await ready, then for each frame renderFrame(i/30) and grab canvas.toDataURL("image/png") (or page.screenshot), piping into ffmpeg -f image2pipe. Run cpu_count - 1 workers on contiguous frame ranges, each producing work/seg_XX.mp4 (lossless-ish -crf 12, -pix_fmt yuv420p). Skip segments that already exist so a crash can resume. Concatenate with the concat demuxer.
• Transitions are drawn inside renderFrame: a white flash (alpha 0 -> 1 -> 0 over ~0.25 s with the scene switch at the peak) or a blur cut (outgoing scene blurs to ~40 px while the incoming scene blurs from 40 px to 0). Place each on a kick close to the section boundary. Vary flash and blur between boundaries.
• Debug flag ?debug=1: logs per-frame draw ledger for the "show each lyric once" check and overlays nothing else on the output.

Look 1: Spotify lyrics card (sections 1 and 3)

Layout (card drawn flat on a ~1080x1500 offscreen canvas, then projected):

• Card: rounded rectangle, deep maroon (take the cover art's dominant colour, darken to roughly #4a0f1a..#661522, subtle vertical gradient).
• Header: cover art thumbnail, song title (Inter 700), artists (Inter 500, 65% white), and the user's Spotify logo at the top. The logo PNG has transparent bars, so draw a white disc exactly the size of the logo circle first, then the logo over it, so the bars read white. View the PNG to measure its circle bounds, do not guess.
• Lyrics: Inter 700, large (about 64-72 px on the card), left-aligned, wrapped within the card margins. The line being sung sits near vertical centre and the list scrolls smoothly (ease-in-out) between lines.
• Depth blur: blur and dim increase with distance from the sung line (blur = min(8, 2.2*distance) px, opacity falling to ~0.35).
• Word state: each word starts dark (about rgba(255,255,255,0.22)) and fades to full white over its aligned start..end with an ease-in-out (cubic). Minimum fade of 0.18 s so very short words are still visible.
• Soft glow: shadowBlur that rises with progress and decays about 0.6 s after the word ends.
• Sparks: when a word is sung, spawn 14-30 spark particles spread across the full width of the word (not one point), each with hash-derived upward/outward velocity, slight gravity drag, life 0.6-1.2 s, additive blend, size shrinking over life, warm white to pale gold.
• Cross glints: 2-4 small four-point stars per word at random positions along it, each flickering for about 0.15-0.25 s.
• Light point: a bright dot with halo at x = wordLeft + progress * wordWidth, riding along the word as it is sung, fading when the word finishes.
• 3D tilt: project the card with a perspective matrix: about rotateY(-18deg) rotateX(8deg) rotateZ(-3deg) plus a slow camera drift (+/-3 deg sine orbit over ~12 s, a slight dolly). Behind the card: dark maroon vignette background with a few soft out-of-focus bokeh dots. Sparks live in card space so they tilt with it.

For section 3 ("Spotify again") reuse the same layout, but start on a different camera angle (mirror the tilt) so it does not look like a repeat.

Look 2: Particle portrait (section 2)

Offline preprocessing (work/make_points.py):

1. Remove each photo's background with rembg (u2net), keep the alpha mask. View the cutouts and fix obviously bad masks (hair, hands) with a quick morphological clean-up before continuing.
2. Crop to the subject, fit into the left ~55% of the frame (the lyrics use the right side), matching scale between the two photos.
3. Build an importance map: CLAHE on grayscale, local contrast (difference from a blurred copy), edges (Canny/Sobel), darkness, masked by alpha. Faces must read: boost eyes, brows, mouth, jaw edges.
4. Weighted stippling: sample 20,000-25,000 points (same count N for both photos) by weighted rejection sampling, then 5-10 iterations of weighted Lloyd (Voronoi) relaxation for even, natural spacing. Dot radius from tone (about 0.8-2.2 px).
5. Pair each dot of photo 1 with one of photo 2 for the morph: sort both clouds by a Hilbert-curve index (or solve optimal transport on clusters with scipy.optimize.linear_sum_assignment) so neighbours stay neighbours.
6. Save work/points.json (Float32 arrays: x1, y1, r1, x2, y2, r2).

Runtime:

• Dots are white on near-black (#050506). Draw with fillRect, or a pre-rendered dot sprite and drawImage, to hold 25k dots per frame.
• Breathing: dot positions scale slightly from the portrait centre and sizes pulse with the kick envelope (about 1.5-3 % scale, 20-30 % size), plus tiny per-dot noise jitter.
• Embers: a few hundred red (#e11d2e) and white particles drifting upward with noise wobble, closed-form from hash, with soft glow.
• Morph on the chosen word's start time tm: each dot moves from photo 1 to photo 2 over about 0.9 s with a per-dot delay (0..0.35 s by angle and distance from the centre), along a swirl path (rotate around the centre by (1 - ease) * 1.6 rad), eased cubic in-out. A flash ring expands from the centre (white ring, 0.5 s, additive) and the portrait brightens briefly.
• Blow apart at the section end: each dot gets an outward velocity from hash plus a curl-noise swirl, accelerates, fades out over ~1 s, then the transition cut hides the rest.
• No artist names or credits anywhere in this section.

Look 2b: Right-side kinetic lyrics (during particles)

Like the "Let Me Love You" kinetic-lyric video:

• Group the lyric lines of this section into blocks of 3-5 rows (a phrase or two). Right column spans about x = 1000..1840; auto-fit the font size to the column width.
• Rows alternate style: Inter 900 uppercase white and Instrument Serif italic in red (#e11d2e).
• Each word is hidden until its sung time, then pops in with a small overshoot (scale 0.6 -> 1.12 -> 1 with easeOutBack, over ~0.22 s, with a slight rise).
• Beat dance: draw letter by letter (position each letter using measureText of the prefix so kerning holds); every letter bounces with the kick envelope (vertical offset -amp * kick * sin(phase + letterIndex*0.5), with a little scale and rotation).
• Block exit: before the next block appears, the block blurs out (blur 0 -> 24 px with opacity to 0 over ~0.25 s) and the next block starts as the first word of it is sung.
• Keep text legible over the portrait (the portrait is on the left, so overlap is minimal).

Look 3 (motion graphics): gold words, moon, cylinder wall (section 4)

Copy work/reference-notes.md for fonts, colours, timings and camera. Defaults when the reference is silent:

• Gold serif words: stacked on screen, centre-aligned, gold gradient (#f6d98a -> #c8953a), words change fast with a blur in and out (blur 18 px -> 0 over 0.12 s on entrance, 0 -> 18 px over 0.1 s on exit) with a slight scale push, timed to each word's aligned start.
• Moon on a starfield: a moon drawn with radial gradients and seeded crater noise, a soft gold-white halo, parallax stars twinkling (hash phase), a slow zoom and drift of the camera.
• Curved lyric wall: lyric lines laid on a cylinder that turns slowly. Each line at angle theta = base + rot(t) is drawn with x = R sin(theta), horizontal scale cos(theta) (via ctx.transform), opacity and brightness cos(theta), blur growing away from the front. Direction and speed from the reference.
• Show each lyric only once: keep a ledger drawnBig[wordIndex]. A word that is currently featured as a big gold word must not also be drawn on the wall, and the wall skips the line being featured (and any duplicate of the same word). In ?debug=1 mode assert that no word index is drawn twice in the same frame and fail the render loudly if it is.

Look 4: Rain-on-glass music player (section 5)

1. Scene (2D canvas, drawn twice): a black-and-white music player: cover card (grayscale cover art), title, artists, progress bar (progress follows section time), and lyric rows that light up as sung (aligned word timings, dark grey to white). Canvas A is the sharp scene, canvas B the same scene with blur(8px), desaturated.
2. Glass pass (WebGL): draw B as the background. Overlay hundreds of small static drops (300-600, radius 3-14 px, seeded) where each drop is a tiny lens: it samples canvas A with inverted and magnified coordinates (the scene appears flipped in each drop), has a dark rim and a small specular highlight. Add a few running drops (6-10) that slide down in uneven steps, leave a thin trail (a clear streak plus a few tiny droplets) and merge-shrink as they go. Closed-form from hash and t, no simulation.
3. Finish: fine film grain (re-seeded per frame from the frame index), vignette, final desaturation to black and white, a gentle slow camera drift.
4. End with a slow fade to black as the audio fades out.

Contact sheet (before the full render)

1. Render about 24 stills with the same code path as the full render: for each section its start, middle and end; a mid-word moment with sparks; the morph at 25 %, 50 %, 75 %; the blow-apart; each transition's peak; two rain frames; the first and last frame.
2. Assemble a labelled grid with PIL (timestamp and section under each thumbnail) at out/contact_sheet.jpg.
3. View it yourself first, fix obvious problems (cut-off text, mask artefacts, a duplicated lyric, logo bars not white), and re-render the affected stills.
4. Show the path and describe what is in it, then ask whether to render the full video or change anything. Do not render the full video before the user says yes.

Final render and encode

1. Check out/ for existing files with the same names and ask before overwriting.
2. Render all frames with the parallel workers. Report progress per segment, and the total time estimate after the first segment.
3. Encode the master (trim audio to the same range as the video if the MP3 is longer):
ffmpeg -f concat -safe 0 -i work/segs.txt -i input/song.mp3 \
  -map 0:v -map 1:a -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -r 30 \
  -af "afade=t=in:st=0:d=0.6,afade=t=out:st=$((DUR-2)):d=2" -c:a aac -b:a 256k \
  -shortest -movflags +faststart out/<song-slug>_lyric_video.mp4
4. WhatsApp copy, 1280x720 under 20 MB: compute video_kbps = (17.5*8192/duration_s) - 96, encode two-pass with -vf scale=1280:720 -b:v ${video_kbps}k -maxrate ... -c:a aac -b:a 96k, verify the file size, and re-encode with a lower bitrate if it is 19.5 MB or more. Save as out/<song-slug>_720p_whatsapp.mp4.
5. Verify both files with ffprobe (resolution, fps, duration equals audio, audio stream present) and sample three frames from each. Report paths, sizes and durations.

Communication

• Keep the user informed at each gate: alignment QA, rap/sung table and section proposal, reference notes summary, contact sheet, final files.
• Ask one question at a time at each gate and wait for the answer. Never continue past the sections proposal or the contact sheet without approval.
• If a step fails (no network for fonts, a bad mask, a poor alignment), say what failed and what you propose. Do not silently substitute a different look.
