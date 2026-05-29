terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
    helm = { source = "hashicorp/helm", version = "~> 2.13" }
  }
}

provider "aws" {
  region = var.region
}

variable "region"      { default = "us-east-1" }
variable "cluster_name" { default = "chargemind" }
variable "node_capacity" {
  default = {
    min     = 3
    max     = 60
    desired = 6
    type    = "m6i.2xlarge"
  }
}

# --- VPC / EKS skeleton (real version would call modules) ---
resource "aws_s3_bucket" "data" {
  bucket = "${var.cluster_name}-data"
  force_destroy = false
}

resource "aws_s3_bucket" "models" {
  bucket = "${var.cluster_name}-models"
  force_destroy = false
}

# --- Kafka MSK / Redshift / Glue would go here ---
# Trimmed for the competition repo; production version uses
# terraform-aws-modules/eks, msk, redshift, etc.

output "data_bucket"   { value = aws_s3_bucket.data.id }
output "models_bucket" { value = aws_s3_bucket.models.id }
