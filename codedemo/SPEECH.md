# TSL Recognition Tech Talk Speech

## Title

Taiwan Sign Language Recognition with MediaPipe Holistic: From Prototype to Edge AI Potential

## 15-Minute Speech

Hello everyone.

Today I will briefly introduce our Taiwan Sign Language, or TSL, recognition
prototype: what it does, how it is built, what challenges we have seen so far,
and why we think edge AI hardware makes this direction promising.

Before I talk about the technology, I also want to explain why this topic
matters.

Communication is important. But for deaf and hard-of-hearing people,
communication can still be difficult in many public places, such as stations,
hospitals, service counters, and government offices.

And sign language is not just another way to display text. For many deaf
people, written language is not the same as their first language. Text and
subtitles can help, but they do not fully replace natural sign language
communication.

I want to start with one simple point:

TSL recognition is not just hand tracking.

If we only track one hand and classify a few poses, we do not really solve the
problem. Real sign language depends on both hands, motion over time, body
posture, head movement, and facial expression. So the system has to understand
coordinated human motion, not isolated static gestures.

That is why our architecture is layered.

Over the past few years, many teams and professionals have tried to build sign
language recognition tools. But because of software and hardware limitations,
many of those systems have had practical constraints in real use, or they have
been difficult to deploy.

In recent years, however, AI capabilities and hardware performance have
improved quickly. That is one reason we believe this is the right time to try
again.

The first layer is the camera capture module. We use a live webcam pipeline so
the operator can see the preview, tracking quality, and recognition result
immediately.

The second layer is MediaPipe Holistic. This is our perception front-end. It
gives us pose, face, left hand, and right hand landmarks in one pipeline.
That is an important design choice, because for TSL the relationship between
the hands, upper body, and face matters.

But Holistic is only the front-end. It gives us landmarks, not language
understanding.

So the third layer is landmark processing. Raw landmarks are noisy. Hands may
briefly disappear. Pose visibility changes with lighting and framing. Before we
send anything to a recognizer, we do smoothing, short carry-forward, quality
checks, signer-relative normalization, and fixed-dimension feature extraction.

The goal is simple: we want the model to learn the sign, not the camera
distance, not the signer position, and not frame-to-frame jitter.

The fourth layer is temporal modeling.

This matters because sign language is a sequence problem. A single frame may
show a hand shape, but meaning often depends on trajectory, timing, hand
interaction, and transitions.

So if I explain the tech stack in the simplest way, it is this:

- camera capture
- MediaPipe Holistic
- landmark extraction and feature processing
- AI model
- sequence recognition
- text decoding

If I explain it a bit more precisely, MediaPipe Holistic is the feature
extractor, and the learned recognizer on top of it is a temporal sequence
model.

Speaker note:
If someone asks what "feature processing" means, the short answer is this: we
take the raw landmarks from Holistic, clean them, normalize them relative to
the signer, and convert them into a stable fixed-format time sequence that the
recognition model can use.

The fifth layer is activity detection and segmentation.

In a real interactive system, the user is not signing every frame. We need a
way to estimate when signing starts and stops. Right now we use a lightweight
activity detector to separate idle frames from signing frames and to propose
recognition segments automatically.

The sixth layer is the backend recognizer and decode path.

The client-side capture stack handles sensing and feature extraction. The
backend handles model loading, inference, and decode. This hybrid design lets
us send features instead of raw video. That helps with latency, payload size,
and privacy.

On the engineering side, this is still an early prototype.

It already includes the major building blocks:

- a live capture application
- landmark overlays and quality feedback
- export tools for training data
- a training pipeline
- evaluation and export tooling
- a backend inference path
- a decode layer

But having these modules does not mean the problem is solved.

It means we now have a concrete system that we can test, improve, and learn
from. It can still go wrong, and there are still many important challenges to
solve before this can be considered production-ready.

At the same time, I want to be very clear:

this project is still in an early stage, and it is not production-ready yet.

We do not claim production-grade TSL recognition today. We do not yet claim
production-grade segmentation, production-grade decoding, or production-grade
generalization across signers and environments.

That is important, because a visually impressive demo can easily create false
confidence. In sign language AI, the difficult part is not drawing landmarks.
The difficult part is building a trustworthy end-to-end system around them.

So what are the main challenges?

The first challenge is data.

This is the biggest one.

To give a sense of scale, Taiwan's Ministry of Health statistics at the end of
2025 recorded 143,181 people with certified hearing-function disabilities.
That category refers specifically to people who hold an official disability
certificate for hearing impairment; it does not equal the entire deaf or
hard-of-hearing population.

Separately, according to official data, by the end of 2025 there were only
about 633 certified sign language interpretation technicians in Taiwan.

MediaPipe gives us landmarks, but it does not give us a TSL dataset. To train a
useful recognizer, we need signer-diverse data collected under realistic
conditions: different people, different signing styles, different lighting,
different backgrounds, and different camera framing.

Without that, a model can look good in a controlled demo and fail immediately
in real use.

The second challenge is feature consistency.

The browser pipeline and the offline training pipeline must match. If the live
system normalizes features one way and the training code expects another, the
model can validate offline but fail online. This is a classic but dangerous
failure mode.

The third challenge is segmentation.

Knowing when a sign starts and ends is hard. If we cut too early, we lose part
of the meaning. If we cut too late, we mix multiple signs together. Our current
activity detector is useful, but segmentation is still one of the key accuracy
bottlenecks.

The fourth challenge is the linguistic gap.

Recognizing motion is not the same as producing readable Chinese text. Gloss
order and written Chinese are not identical. So even when recognition is
correct, the decode layer still has to handle rewrite, ambiguity, and language
presentation.

The fifth challenge is robustness.

In the real world, hands overlap, one hand may disappear, the signer may move
too close or too far from the camera, the background may be cluttered, and
lighting changes. A usable system has to stay stable under those conditions.

So if I summarize the engineering lesson from this project, it is this:

MediaPipe Holistic is the perception substrate, not the full solution.

The real system is the full pipeline:

- capture
- Holistic landmark extraction
- landmark filtering and normalization
- temporal feature construction
- AI model inference
- segmentation
- sequence recognition
- decoding
- confidence-aware output

Now let me shift to why we think edge AI matters here.

Even though this project is still early, we already see strong potential for
edge deployment on Intel hardware.

Intel OpenVINO gives us a practical optimization and deployment path for
trained models across Intel compute targets.

When we look at newer Intel platforms such as Panther Lake, one important point
is not only performance, but power efficiency. For a sign language system that
may run continuously on-device, power efficiency affects thermals, battery
life, form factor, and deployment flexibility.

We also see value in heterogeneous compute:

- the NPU for efficient AI inference
- the GPU for parallel acceleration
- the CPU for orchestration and system control

And on workstation-class systems, Arc Pro GPU computing gives us another path
for heavier experimentation, model development, and stronger local inference
setups.

Why does that matter?

Because the opportunity is not just to run a demo faster. The opportunity is to
build a practical edge AI stack with:

- low-latency local inference
- better privacy because raw video can stay on device
- more deployable systems for kiosks, assistive tools, and on-premise demos

So the message I want to leave with you is balanced.

This is not a finished product. It is an early but serious engineering
prototype.

What is encouraging is that the core architecture already works, and with Intel
edge AI hardware we can see a credible path toward practical local deployment.

The next milestone for us is straightforward:

- collect better signer-diverse data
- train and validate a real model artifact
- run the backend fully in model mode
- continue improving segmentation, decoding, and robustness

If we keep closing those gaps step by step, we believe this can grow from a
prototype into a useful edge-deployed TSL system.

Thank you.

## Short Closing Version

If you need a shorter ending:

This project is still early and not ready for production yet, but the
architecture is real: MediaPipe Holistic for perception, temporal sequence
modeling for recognition, and a backend decode path for text output. The
biggest challenges are still data, segmentation, feature consistency, and
robustness. What gives us confidence is the edge AI direction: with Intel
OpenVINO, Panther Lake power efficiency, the NPU, and Arc Pro GPU computing,
we can already see the potential for low-latency, privacy-preserving local TSL
recognition.

## Slide-Friendly Summary

### Slide 1: Problem

- TSL recognition is not just hand tracking
- meaning depends on both hands, body, face, and motion over time

### Slide 2: Current Stack

- Camera capture module
- MediaPipe Holistic
- feature processing
- sequence recognition
- text decoding

Speaker note:
"Feature processing" here means smoothing, quality checks, signer-relative
normalization, and fixed-dimension feature extraction. The goal is to turn raw
landmarks into stable sequence features, not to send noisy points directly into
the model.

### Slide 3: What Exists Today

- live browser prototype
- exportable training artifacts
- training, evaluation, and export pipeline
- backend inference path

### Slide 4: Honest Status

- early-stage prototype
- not production-ready yet
- architecture works, but data and validation are still limited

### Slide 5: Main Challenges

- signer-diverse data
- segmentation
- feature consistency
- decoding and language gap
- robustness in real conditions

### Slide 6: Why Edge AI

- low-latency local inference
- better privacy
- practical deployment path
- Intel OpenVINO, Panther Lake, NPU, Arc Pro GPU

### Slide 7: Takeaway

- MediaPipe Holistic is the front-end, not the full solution
- the real value is the full end-to-end pipeline
- the prototype is early, but the technical direction is promising
