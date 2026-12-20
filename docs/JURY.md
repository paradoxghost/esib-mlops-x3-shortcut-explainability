# Five-minute jury defense

Practice each answer aloud in about 20–30 seconds. The first sentence is enough if the jury interrupts. Use the three study pointers to reconstruct the argument without memorizing a script.

**1. How do you know the logo became a shortcut? Covering an object could cause any classifier to fail.**

We changed the same pixels for both models. Among 3,538 non-fish, false fish predictions went from 5 to 137 for the marked model and from 5 to 7 for the clean control. Both lost some accuracy. The extra errors specifically toward tench, the class linked to the logo during training, are the strongest evidence. **Study X3_Report.pdf, Fig. 1, and evidence/summary.json, entered_tench and left_tench.**

**2. Does a 56% heatmap share prove that 56% of the prediction was caused by the logo?**

It means 56% of positive Grad-CAM mass fell inside a corner occupying 4% of the image, averaged over 20 stamped non-fish. We explain a fixed tench score. Grad-CAM uses logits and LIME approximates probabilities, so their scales differ. The controlled change in predictions is our evidence of dependence. **Study explain.py, attribution(), and report Fig. 2.**

**3. What is the weakest part of the evaluation?**

One training seed, one checker design and one location limit the claim. The explanation cohort has only 20 images in each class group, and the chain saw was deliberately selected for a clear flip. The full split gives frequency for this intervention. I would repeat with other seeds, corners, neutral occluders and a separately sourced image set. **Study sample.py, the mask and idxmax selection, and evidence/validation.json.**

**4. Why compare two MobileNets, and how did you handle leakage?**

The question is whether the training correlation changes behavior. We therefore kept the architecture, initialization, batch ordering and optimizer the same. Training uses only the official 9,469-image training folder. No identical JPEG crossed into the 3,925-image validation folder. That check cannot rule out near duplicates or overlap with ImageNet pretraining.

**5. Why are the Grad-CAM and LIME numbers different?**

Grad-CAM upsamples a coarse 5 × 5 map from the last feature block. LIME perturbs SLIC regions and spreads a positive coefficient over each region’s pixels. Its local model only approximates the classifier. Both concentrated more evidence in the corner after stamping the marked model; Grad-CAM showed the effect more clearly and was faster on this run.

**6. Why explain tench if the model predicts chain saw or dog?**

A before/after comparison needs the same question on both sides. We ask what supports the tench score, regardless of which class wins. On the marked chain saw, that score rises from about 7.10% to 99.9952%. The interface also supports the predicted-class target for a different question.

**7. What would fail in production, and what would you improve first?**

A camera or supplier might add a logo to unrelated objects. Clean accuracy alone would miss the resulting directional error. I would retain a paired test set and compare false tench calls before promoting a candidate, then expand the test across source styles. Our current project stores model-linked evidence and tests this example locally. It has no automated production release gate.

**8. Why use MLflow if you already have saved weights?**

Weights reproduce a prediction, while a registry run tells us which training, metrics and maps go with it. FastAPI checks a checkpoint digest and uses that digest in its model cache key. Each response names its version, run and artifact path. During rehearsal we downloaded the stored scores and pixels and matched them to the actual HTTP response.

**9. Why are nine Grad-CAM maps missing from the share average?**

They contained no positive mass for the target. Dividing by zero would make the share undefined. They remain in the stored evidence and report coverage. For stamped non-fish, all 20 marked-model Grad-CAM maps contributed, versus 17 clean-model maps. A share of zero is different: there is positive mass elsewhere but none inside the corner.

**10. Why can a clean checkpoint still perform worse after you add the logo?**

The patch replaces visual evidence and introduces an unusual texture. The clean model’s full-set accuracy dropped from 94.93% to 92.48% when non-fish were stamped, yet its false tench count increased by only two net. That distinction between general degradation and a class-specific error explains why we report both accuracy and counts.
