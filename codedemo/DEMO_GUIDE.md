# Demo Guide

## Product Name

Taiwan Sign Language Recognition

## Quick Positioning

This is a live Taiwan Sign Language recognition demo.

It uses a camera to track face, body, and hand movement, then converts that
motion into features for sign recognition and text output.

Important message for visitors:

This is a technology demo, not a finished interpreter product. It shows the
direction and potential of the system, but it is not production-ready yet.

## 10-Second Booth Intro

Use this when a visitor just walks up:

"This is our Taiwan Sign Language recognition demo. The system uses a camera to
track the face, body, and both hands, then analyzes the motion over time and
turns it into text."

## 20-Second Booth Intro

Use this when the visitor wants one more sentence:

"This is our Taiwan Sign Language recognition demo. It does not only look at
hand shape. It also uses body and facial context, then processes the motion as
a sequence over time. What you see here is an early-stage system that shows the
direction of local and edge AI sign language recognition."

## 40-Second Booth Intro

Use this when the visitor is interested but you still want to stay concise:

"This is a live Taiwan Sign Language recognition demo. A camera captures the
signer, MediaPipe Holistic tracks the face, upper body, and both hands, and the
system converts those landmarks into motion features for sequence recognition.
The goal is to explore low-latency, camera-based sign language recognition with
a path toward local and edge AI deployment. It is still an early-stage system,
so it can make mistakes, but it shows the architecture and user experience we
are building toward."

## What The Visitor Should Notice

When presenting the demo, point out these things:

- The system tracks face, body, left hand, and right hand at the same time
- The overlay shows tracking regions and quality information
- The result is based on motion over time, not only on a single frame
- The system is designed to support local or edge AI deployment

## Simple Technical Story

If the visitor asks how it works, use this version:

"The camera first captures the signer. Then MediaPipe Holistic detects body,
face, and hand landmarks. The system cleans and normalizes those landmarks,
turns them into stable motion features, and sends them into a sequence
recognition pipeline. The final result is shown as text."

Short version:

camera -> landmarks -> features -> sequence recognition -> text

## Product Specs And Features

### Core Specs

- Input: live camera capture
- Perception: MediaPipe Holistic
- Capture pipeline: live webcam stream with face, pose, and hand tracking
- Tracked regions: face, pose, left hand, right hand
- Processing: smoothing, normalization, and feature extraction
- Recognition approach: temporal sequence recognition
- Output: on-screen recognition result and backend text response
- Data export: `Export Window` and `Export Session`

### Demo Features

- Live camera preview
- Real-time tracking overlay
- Region labels and quality scores
- Result display area
- Capture guidance feedback
- Session export for training and evaluation
- Camera reconnect and session reset support

## Tech Stack

Use this section when a visitor asks what technologies are inside the demo.

### Main Stack

- Camera capture module
- MediaPipe Holistic for landmark detection
- Landmark smoothing and signer-relative normalization
- Fixed-dimension feature extraction
- Temporal sequence recognition pipeline
- Backend inference and text decoding

### Simple Technical Flow

- Camera input
- Face, pose, and hand landmarks
- Feature processing
- Sequence recognition
- Text output

### Slightly More Technical Explanation

The system first detects landmarks for the face, upper body, and both hands.
Those landmarks are then cleaned and normalized so the model focuses more on
the sign itself and less on camera distance or position in the frame. The
processed landmarks are converted into stable feature sequences, and the
recognition pipeline uses those sequences to estimate the sign and generate the
displayed text result.

### If Someone Asks About AI And Edge AI

You can say:

"The demo uses a landmark-based recognition pipeline instead of trying to
understand raw video directly. That makes the system more practical for local
or edge AI deployment, where latency, privacy, and compute efficiency matter."

### If Someone Asks Where The AI Model Is

You can say:

"The demo uses AI models in two main places. First, MediaPipe Holistic detects
the face, body, and hand landmarks from the camera image. Second, a temporal
recognition model uses the landmark sequence over time to estimate the sign or
phrase."

You can also add this clarification:

"The middle part, such as smoothing, normalization, and feature extraction, is
not the AI model itself. That part prepares the data so the recognition model
can use it more reliably."

## What Makes This Demo Interesting

This is the value story to emphasize:

- It uses full-body context, not only hand tracking
- It treats sign language as motion over time, not as a static pose problem
- It shows how perception, feature processing, recognition, and text output fit
  together
- It supports a future path toward low-latency local and edge AI deployment

## Why This Matters

This demo is not only about technology. It is also about accessibility and the
real gap between communication needs and available support resources.

You can use this short context when introducing the problem:

"As of 2024, the number of people with hearing disabilities in Taiwan had
already exceeded 135,000. However, by the end of the same year, there were only
616 certified sign language interpreters. The annual pass rate for the skills
certification exam was below 30 percent, and only 67 people had passed the
Level B sign language interpretation skills certification."

This helps explain why sign language technology is worth exploring, even though
the system is still in an early stage.

## What Not To Overclaim

Do not describe this as:

- a finished product
- a production-ready sign language interpreter
- a complete solution to Taiwan Sign Language translation
- a system with guaranteed accuracy across all users and conditions

Safer wording:

- "early-stage system"
- "technology demo"
- "recognition demo"
- "directional prototype work"

## Current Limitations

If the visitor asks about maturity, use this honestly:

"This system is still in an early stage. It can work well in some demo
conditions, but it can also make mistakes. Performance still depends on data
coverage, segmentation quality, lighting, framing, signer variation, and how
well the motion is captured."

Key limitations:

- recognition may fail in difficult capture conditions
- accuracy is still limited by training data and segmentation quality
- different signers and environments can affect performance
- the current demo should not be presented as a final interpreter

## Suggested Demo Flow

1. Start with the 10-second or 20-second intro.
2. Ask the visitor to look at the overlay.
3. Point out that the system follows the face, body, and both hands together.
4. Explain that the model uses motion over time, not a single frame.
5. Show the result area.
6. If the visitor is technical, explain the simple technical story.
7. If the visitor asks about product maturity, use the limitation wording directly.

## Best Practices For Booth Staff

- Keep the signer centered in the camera view
- Make sure both hands and the upper body remain visible
- Use stable lighting when possible
- Keep the explanation short unless the visitor asks for more
- Emphasize potential and direction, not completion
- Set expectations clearly when discussing accuracy or production use

## Good Answers To Common Questions

### "Is this already a finished product?"

"Not yet. This is a technology demo that shows the system direction, but it is
not production-ready yet."

### "Is it only tracking the hands?"

"No. It also uses face and body context, because sign language depends on more
than hand shape alone."

### "Is this running as a sequence model?"

"Yes. The system looks at motion over time, not just one frame."

### "Why is edge AI important here?"

"Because local processing can help reduce latency, improve privacy, and make
deployment more practical for real-world devices."

## Key Message To Leave Behind

This demo matters because it shows a practical technical path:

- camera-based capture
- full-body landmark understanding
- motion-based sign recognition
- a path toward local and edge AI deployment

That is the message visitors should remember after they leave the booth.
