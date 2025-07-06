DedLift Data Collector Project: Contributor Guidelines

Welcome to the DedLift Data Collector project. This initiative is a critical sub-component of our larger model development efforts, focused on generating high-quality training data.
Repository Access and Contribution Policy

This is a private repository. Access is restricted to authorized contributors only. If you are part of this project and have not yet been introduced to the team, please contact the administrator, ChironexJelly, immediately.

Contribution Guidelines:

    Branching: All contributions must be made on a new, dedicated branch. Please create your own branch for any development work.

    Pull Requests (PRs): Your first pull request will be prioritized for review and acceptance. All subsequent PRs will undergo a thorough review process.

    Code Quality & Suggestions: We encourage you to explore the existing codebase, identify areas for improvement, suggest updates, or propose alternative solutions. Please submit these via a pull request with a clear description of your changes and rationale.

    Security & Integrity: This is a secure development environment. Any attempts to compromise the repository's integrity or engage in unauthorized activities will result in immediate removal from the project without further discussion.

Project Overview: DedLift Data Collector

The DedLift Data Collector is designed to capture and process video data for model training. It leverages computer vision techniques to detect and analyze human pose.

Technical Requirements & Considerations:

    Core Technologies: The application primarily utilizes MediaPipe for pose detection and OpenCV for camera input and video processing.

    Hardware Capability: Running this application requires substantial computational resources. A capable processor (CPU) is essential for smooth operation.

    GPU Acceleration: While the current base code does not explicitly utilize GPU, we strongly recommend installing CUDA and cuDNN on your local machine. This will enable potential future GPU acceleration and optimize performance. The application is designed to be compatible with various local system configurations.

    Dependencies: It is CRITICAL to review and install all dependencies listed in the requirements.txt file before attempting to run the application. Failure to do so will result in runtime errors.

We appreciate your contribution to this vital project.
