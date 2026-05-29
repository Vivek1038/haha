{{- define "chargemind.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "chargemind.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "chargemind.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
