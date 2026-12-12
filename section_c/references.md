# Section C technical references

Sources checked 12 December 2026 IST. Region and rate evidence is public documentation. It establishes service capability and published prices. It cannot establish a specific account's quota, contractual terms, configuration or measured performance.

| Source | Use |
|---|---|
| [AWS Gemma 3 12B model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-3-12b-it.html) | Mumbai in-region support and model ID for InvokeModel streaming. |
| [AWS Bedrock on-demand pricing](https://aws.amazon.com/bedrock/pricing/) | Mumbai Gemma 3 12B standard rates of $0.11/M in, $0.34/M out. |
| [AWS Bedrock endpoint and quota reference](https://docs.aws.amazon.com/general/latest/gr/bedrock.html) | Published per-model quotas. Check the deployment account independently and load-test. |
| [AWS Bedrock private endpoints](https://docs.aws.amazon.com/bedrock/latest/userguide/vpc-interface-endpoints.html) | Private VPC routing and endpoint restrictions for Bedrock Runtime. |
| [AWS Bedrock retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html) | Enforce retention mode none for permitted operation/model and disable body logging. Gate release on account proof of retention and exact routing. |
| [AWS region inventory](https://docs.aws.amazon.com/global-infrastructure/latest/regions/aws-regions.html) and [EC2 regional instance availability](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html) | Mumbai and Hyderabad are in India. Reserve required capacity/account quotas before launch. |
| [AWS S3 bucket region behavior](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingBucket.html) | Configure encrypted regional buckets and explicit replication only to the India-region DR bucket. |
| [AWS EC2 on-demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/) and [Mumbai instance quote cross-check](https://instances.usage.ai/aws/ec2/region/ap-south-1) | CPU and GPU on-demand pricing. Regional line-item estimates should be confirmed in the AWS calculator before procurement. |
| [AWS EBS pricing](https://aws.amazon.com/ebs/pricing/) and [AWS S3 pricing](https://aws.amazon.com/s3/pricing/) | Regional storage, snapshot and request pricing. This design uses rounded planning rates and request allowances. |
| [OpenSearch vector filtering](https://docs.opensearch.org/latest/vector-search/filter-search-knn/index/) | Native efficient k-NN filtering with a supported engine. Use shared server-side filters in both ANN and lexical branches. |
| [Multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-base) and [Tesseract language files](https://github.com/tesseract-ocr/tessdoc/blob/main/Data-Files.md) | Self-hosted multilingual embedding and Hindi OCR of source PDFs. |
