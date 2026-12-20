# CPU deployment and rollback

The GitHub upgrade uses the Hugging Face Docker SDK, a single process on port 7860, pinned CPU PyTorch wheels, no GPU and no persistent upload storage. Before the Cobalt release, the public Docker Space ran `mitbih-patient-v1` at `f4a569bcea2ca51926c8d61e615c34c941fa6edb`. Merging GitHub code does not publish it to Spaces.

1. Build from the verified GitHub merge SHA and run the container locally with two vCPUs and a 16 GB memory limit.
2. With deployment authorization, push the release to a staging Docker Space on CPU Basic. Use the repository's README metadata and Dockerfile. The app needs no mounted storage, token, authentication secret or external dataset download at runtime.
3. Review container startup logs and verify `/api/health` returns `mitbih-patient-v2`. Load the workspace and evaluation pages, analyze a public sample, upload a short de-identified test CSV and export a PDF.
4. Only after staging passes and the Space owner authorizes promotion, sync the verified tree to the production Space. Record the deployed SHA, SDK, port and hardware. Check a cold startup as well as a warm request.
5. To roll back, restore the previously verified Space tree in a new commit, including its original SDK metadata and app files. Confirm the original Space revision's health and validate known public sample, export and browser behavior. If production had an external storage mount, preserve its state while restoring the application revision.

[Existing Space](https://huggingface.co/spaces/shivams496/Pulsewatcher), [Hugging Face Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker), [Spaces hardware](https://huggingface.co/docs/hub/spaces-overview).
