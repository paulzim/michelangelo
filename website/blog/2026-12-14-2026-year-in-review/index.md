---
slug: 2026-year-in-review
title: "Michelangelo AI in 2026: Opening Doors and Building Together"
title_meta: "2026 Year in Review: Open-Source ML Platform"
description: "Michelangelo AI's 2026 in review: Uber's ML platform went open source, shipped its first releases, opened community spaces, and hit the road."
authors: [michelangelo-team]
image: ./michelangelo-ai-2026-year-in-review-social-card.jpg
keywords: [michelangelo ai, michelangelo, open source machine learning platform, mlops, kubernetes, uber, year in review]
tags: [community, year-in-review, events]
---

![Illustration of a hand painting the number 2026 with a brush on a cracked fresco wall](./michelangelo-ai-2026-year-in-review.jpg)

Publishing a repository is a milestone. Building an open-source project is an ongoing collaboration. For Michelangelo AI, the end-to-end, Kubernetes-native platform for building, training, evaluating, and serving ML models, 2026 brought both. We opened the doors to the public, creating spaces for developers to connect, and steadily improved the platform that brings machine learning workflows together.

Along the way, there were releases to ship, technical challenges to tackle, and opportunities to meet the people excited about building with us.  There were also remote-control cars… but we'll get to those.

<!-- truncate -->

As the year draws to a close, here's a look back at the work, conversations, and contributions that shaped Michelangelo AI's first year in the open.

## Opening the doors: from internal platform to open source

The public milestones arrived in March, but the work began well before them.

During the opening months of the year, the team worked to prepare elements of Uber’s internal machine learning platform for life beyond Uber. Michelangelo AI isn't a separate product or a from-scratch rewrite. It is the core of the platform Uber runs, starting with its Kubernetes-native control plane, moved out of Uber's internal codebase and into the open, with the parts that depend on Uber's internal systems replaced by pluggable interfaces. Uber is also bringing the open-source components back into its own platform, one at a time, with the goal of Uber and the community running the same core. The aim was a foundation that developers could understand, adapt, and run in their own environments.

The motivation was straightforward. Building machine learning systems takes much more than training a model. Teams have to connect data preparation, training, evaluation, deployment, and the infrastructure behind each step. Excellent tools exist throughout that ecosystem, but making them work together is still a substantial engineering task. Michelangelo AI's open-source direction centers on a shared, extensible foundation for the machine learning lifecycle, so that every team doesn't have to assemble the same infrastructure from scratch.

On March 17, The New Stack published [an article by Uber engineers Eric Wang and Ying Zheng on how Uber standardized machine learning at scale](https://thenewstack.io/uber-standardized-ml-scale/). A week later, on March 24, the [Michelangelo AI repository became public](https://github.com/michelangelo-ai/michelangelo), coinciding with an [introduction to Michelangelo AI in the KubeCon Europe opening keynote](https://www.youtube.com/watch?v=zKItfTuhOlI&t=1618s).

![KubeCon Europe 2026 keynote hall: the big screens show a Michelangelo AI title slide and Melda Salhab speaking on stage, with the audience seated in front](./kubecon-europe-2026-keynote.jpg)
*Melda Salhab talking about Michelangelo AI at KubeCon Europe 2026*

Michelangelo AI was no longer something developers could only read about. There was code to explore, and a chance to help shape what came next.

## Making room at the table: a community takes shape

Opening the repository created a starting point. The next step was making the project easier to find, try, and talk about.

On April 22, [michelangelo-ai.org](https://michelangelo-ai.org/) went live, giving Michelangelo AI a home on the web. Installing the platform got easier, too. In May, a [Helm chart](/docs/operator-guides/helm-chart) gave the control plane (the services that coordinate the platform's work) a Kubernetes installation path. Optional bundled workflow engines followed, along with settings for connecting infrastructure a team already runs.

Those details matter to platform engineers. Configuration checks that fail early, automatic database setup, and a switch for each service are what turn a repository into something a team can evaluate in its own environment.

### A first release and new places to connect

June brought a particularly meaningful combination: **Michelangelo AI's first coordinated release, [v0.3.0](https://github.com/michelangelo-ai/michelangelo/releases/tag/v0.3.0), and the launch of its community spaces.** The release gave developers a common version to install, discuss, and build on. [Slack](https://join.slack.com/t/michelangelo-ai/shared_invite/zt-4aja31p6t-_Yl_lWizcMxs8FFC4evZzQ) and [GitHub Discussions](https://github.com/michelangelo-ai/michelangelo/discussions) gave people places to ask questions, trade ideas, and meet the people working on the project.

Behind the scenes, release automation took shape too. Nightly builds, release candidates, compatibility testing, and image scanning made the path from development to distribution repeatable. By November 4, [v0.13.0](https://github.com/michelangelo-ai/michelangelo/releases/tag/v0.13.0) was out: eleven releases in a little over four months.

The platform's foundations grew alongside the release process. Deleting a pipeline now cancels and cleans up its runs and related work. [Model packaging and publishing](/docs/user-guides/train-and-deploy-models/push-models-and-artifacts) connect training output to the next step in a workflow.

On July 30, another milestone arrived: the first pull request from an external contributor beyond the project's partners was merged. [Gabriel Prado](https://github.com/Capiru) found Michelangelo AI through his own side projects; he was curious how a package for running an ML platform worked in practice. His [first merged pull request](https://github.com/michelangelo-ai/michelangelo/pull/1605) fixed how Ray tasks choose their Kubernetes namespace. When it ran into CI checks that failed for pull requests from forks, he [fixed those as well](https://github.com/michelangelo-ai/michelangelo/pull/1609), smoothing the way for every outside contributor who followed.

That deserves a celebration of its own. It's a reminder that the project's future doesn't have to be written by its original team alone.

Partners helped shape the platform, too. [Grab](https://www.grab.com/sg/)'s ML platform team uses Michelangelo AI to orchestrate and run ML pipelines, and in 2026 its engineers had more than 30 pull requests merged across the pipeline, trigger, and storage components. They also proposed [declarative pipelines](https://github.com/michelangelo-ai/enhancements/pull/24) through the project's RFC process and volunteered to build them. We'd love to welcome more partners like Grab. If your organization wants a hand in where Michelangelo AI goes next, [add it to our adopters list](https://github.com/michelangelo-ai/michelangelo/blob/main/ADOPTERS.md), bring a proposal to the [enhancements repository](https://github.com/michelangelo-ai/enhancements), or say hello on [Slack](https://join.slack.com/t/michelangelo-ai/shared_invite/zt-4aja31p6t-_Yl_lWizcMxs8FFC4evZzQ).

## Taking the conversation on the road: Ray Summit, KCD, WeAreDevelopers

In the second half of the year, Michelangelo AI's story reached more developer communities.

On August 25, a [Ray Summit session on scaling PyTorch training with Ray Data on Michelangelo AI](https://www.youtube.com/watch?v=lhOq0h7KPK8) took a technical look at distributed training.

![Ke Chen and Arushi Arora on stage at Ray Summit 2026, beside a screen showing their talk title, Scaling PyTorch Training with Ray Data on Uber's AI platform - Michelangelo](./ray-summit-2026-pytorch-michelangelo.jpg)
*Ke Chen and Arushi Arora presenting PyTorch and Michelangelo AI at Ray Summit 2026*

September brought talks at [Kubernetes Community Days SF Bay Area](https://www.youtube.com/watch?v=OoaxDU_sxjE) and [WeAreDevelopers World Congress North America](https://www.wearedevelopers.com/videos/100383-it-s-alive-taming-the-mlops-franken-stack-write-run-and-serve-with-michelangelo) (a free account is needed to watch), continuing the conversation about connecting the pieces of the machine learning stack.

![Paul Zimmerman and Eric Wang on stage at KCD SF Bay Area 2026, in front of a projected slide titled Kubernetes-native ML mesh](./kcd-sf-bay-area-2026-code-to-cluster.jpg)
*Paul Zimmerman and Eric Wang presenting "Code to Cluster" at Kubernetes Community Days SF Bay Area 2026*

Each talk came at the same problem from a different angle: helping developers spend less effort stitching infrastructure together and more on the machine learning work they want to do.

### More to share at every stop

While those talks were happening, development continued across the platform. Several themes stood out:

- **More flexible training and experimentation.** [Training on Ray Train](/docs/user-guides/train-and-deploy-models/distributed-training) gained more distributed PyTorch strategies and an XGBoost trainer. [Pluggable experiment tracking](/docs/operator-guides/experiment-tracking) lets teams connect the tools they already use.
- **Consistency between training and serving.** [Native feature transforms](/docs/user-guides/train-and-deploy-models/native-feature-transforms) fit preprocessing on training data and package the result with the model, so the same steps run when the model is served.
- **Quality checks before publication.** [Evaluation](/docs/user-guides/train-and-deploy-models/evaluate-models-and-read-reports) added configurable metrics, scoring across data segments, and threshold checks that can stop a workflow before a model moves downstream.
- **More controlled model rollouts.** [Progressive deployment](/docs/operator-guides/serving#deployment-lifecycle) moves a model through a one-replica canary, verification on every replica, a traffic switch, and an observation period, and rolls back when configured health or metric checks fail.
- **More control for platform operators.** Opt-in [Kubernetes-native authentication and authorization](/docs/operator-guides/setup/authentication) supports identity tokens and familiar role-based access control. Studio's configuration-driven interface also expanded, giving developers more ways to work with and customize the platform.

## From model workflows to model cars: KubeCon North America

The year's conference journey culminated at KubeCon North America in November, where Uber offered two very different ways to engage. At the **Activation Zone**, attendees could race remote-control cars. At the **Demo Booth**, visitors could take a closer look at Michelangelo AI itself, explore the platform in detail, and talk with the team behind the project.

![Attendees gathered around a model road track under a large Uber sign at Uber's Activation Zone on the KubeCon North America 2026 show floor](./kubecon-north-america-2026-uber-activation-zone.jpg)
*Uber's Activation Zone at KubeCon North America 2026*

On November 11, Viv Keswani took Michelangelo AI to the KubeCon main stage with the keynote [*Built on Kubernetes. Proven at Uber Scale. Now Open Source.*](https://www.youtube.com/watch?v=OCvw8PLOudY)

![Viv Keswani speaking at a podium on the KubeCon North America 2026 main stage, next to a giant slide reading Built on Kubernetes. Proven at Uber Scale. Now Open Source.](./kubecon-north-america-2026-viv-keswani-keynote.jpg)
*Viv Keswani presenting a keynote on Michelangelo AI at KubeCon North America 2026*

From the repository’s public debut in March to that November spotlight, the project had gained releases, capabilities, community spaces, and new contributors. As of the writing of this article, Michelangelo AI had 12 releases (v0.3.0 → v0.13.0), got 279 stars, and had 33 forks. In fact, the [Linux Foundation LFX Insights wrap-up for Michelangelo AI in 2026](https://insights.linuxfoundation.org/wrapped/michelangelo-ai) noted several metrics, including:

* 76 active contributors, including 48 first-timers
* 1,042 commits
* 1,132 PRs merged
* 56,593 lines of code added

## The next chapter is ours to build

Looking back at 2026, the milestones matter, and so do the people behind them.

To everyone who contributed code, tested an installation, asked a question, shared feedback, attended a session, or stopped by for a demo: thank you.

Open source grows through many kinds of participation. A documentation fix helps the next developer get started. A thoughtful question can expose an assumption. A bug report makes the platform better for everyone who follows.

As we head into 2027, the invitation remains open and we’re excited to see what’s next. Uber foundation model work offers some concrete starting points for collaboration. Teams from various business surfaces could contribute public benchmarks to Michelangelo’s evaluation framework so developers can compare models against the same baselines, using the same data splits and metrics. Another candidate is a standalone semantic ID (SID) tokenizer that converts embeddings into compact codes and packages the codebook with the model, so training and serving use the same mapping.

Interested in any of this? You don't have to start with a big contribution. Here are some simple first steps:

- Check out the [Michelangelo AI open source repo](https://github.com/michelangelo-ai/michelangelo/).
- Try Michelangelo AI on your laptop with the [sandbox setup guide](/docs/getting-started/sandbox-setup).
- Pick up a [good first issue](https://github.com/michelangelo-ai/michelangelo/labels/good%20first%20issue) or read the [contributing guide](/docs/contributing).
- Say hello on [Slack](https://join.slack.com/t/michelangelo-ai/shared_invite/zt-4aja31p6t-_Yl_lWizcMxs8FFC4evZzQ) or in [GitHub Discussions](https://github.com/michelangelo-ai/michelangelo/discussions).

**Thank you for being part of Michelangelo AI's 2026. Let's keep building together.**
